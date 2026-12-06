#!/usr/bin/env python3
"""Build real-OSS, natively verified interactive TransformRepoEnv F2 & F3 tasks.

Produces under `runs/stage5-futamura-f23-interactive/`:
  - `train.jsonl`: 22 diverse interactive F2 (compiler generation & compiler application)
    and F3 (compiler-generator self-application & generator application) `repo_transform_cli`
    tasks across two independent real-OSS engines (`lm.mix` in `lm.pseudo/1` and Haskell
    `Flowchart` AST in `enotvtapke/partial-evaluator`) and five real-OSS interpreter lineages.
  - `dev.jsonl`: 7 strictly disjoint held-out F2/F3 interactive tasks (wholly held-out
    interpreters `developit/dlv`, `Similix/Mixwell`, `Twilio OpenAPI JSON Pointer`, held-out
    Git `ko.po` catalog, held-out `lm.mix` F3 window tested on held-out interpreters, and
    held-out Flowchart F3 window `03`), with zero overlap against train or `eval-stage5-operators.py`.
  - `teacher.jsonl`: Verified passing multi-turn `TransformRepoEnv` trajectories (`repo.read` ->
    `repo.edit` [using `json_content` for JSON/IR artifacts] -> `repo.run_test` -> concise submit)
    for every train task.
  - `report.json`: Complete positive, negative-control, token-budget, and disjointness receipts.
"""
from __future__ import annotations

import argparse
import base64
import copy
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (
    str(REPO_ROOT / "training"),
    str(REPO_ROOT / "tools"),
    str(REPO_ROOT / "tools/futamura/lm_mix/transfer"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from notation import REFERENCE as SHARED_POS_REFERENCE, decode as decode_shared, encode as encode_shared  # noqa: E402
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from tinker_multimodal.pseudo_notation import module_reference  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot  # noqa: E402
from windows import assemble as assemble_slots, plan as plan_slots  # noqa: E402


OUT_DIR = REPO_ROOT / "runs/stage5-futamura-f23-interactive"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
PURE_MIX_REV = "ad7b15dae99d8109b724062c0ded35ad5fdd99f1"
SIMILIX_REV = "44ac2d70fbb1367bb6029d1267a7adc282b5415a"
FLOWCHART_REPO = "https://github.com/enotvtapke/partial-evaluator"
FLOWCHART_REV = "6eace521a7f6542c6718225547857a485bb42e8d"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def wire(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_json(obj: Any) -> str:
    return b64_bytes((wire(obj) + "\n").encode("utf-8"))


def world_digest(files: dict[str, bytes]) -> str:
    with tempfile.TemporaryDirectory(prefix="f23_world_") as td:
        root = Path(td)
        for name, raw in files.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return snapshot(root)


# ---------------------------------------------------------------------------
# 1. Standalone Node.js lm.pseudo/1 evaluator + decoder + window assembler
# ---------------------------------------------------------------------------

def build_lm_pseudo_eval_mjs() -> str:
    """Extract pure instantiate() from tools/lm_pseudo/core.mjs (zero external deps) + IR decoder."""
    core_lines = (REPO_ROOT / "tools/lm_pseudo/core.mjs").read_text(encoding="utf-8").splitlines()
    # Keep lines from `const uninitialized = Symbol(...)` onward (no acorn import / compile()).
    start_idx = next(i for i, line in enumerate(core_lines) if line.startswith("const uninitialized ="))
    runtime_tail = "\n".join(core_lines[start_idx:])
    header = """// Standalone lm.pseudo/1 evaluator (instantiate only; extracted verbatim from tools/lm_pseudo/core.mjs)
import {posix} from 'node:path';
const binaryOps = new Set(['+', '-', '*', '/', '%', '===', '!==', '==', '!=', '<', '>', '<=', '>=', 'in', 'instanceof', '**', '&', '|', '^', '<<', '>>', '>>>']);
const unaryOps = new Set(['!', '+', '-', 'typeof', '~', 'void', 'delete']);
const compoundOps = new Set(['+=', '-=', '*=', '/=', '%=', '**=', '<<=', '>>=', '>>>=', '&=', '|=', '^=']);
const parseStaticData = JSON.parse.bind(JSON);
"""
    decoder = """
const FIELDS = {
  jsonData: ['json'], literal: ['value'], get: ['name'], member: ['object', 'property'],
  unary: ['operator', 'arg'], binary: ['operator', 'left', 'right'],
  logical: ['operator', 'left', 'right'], conditional: ['test', 'yes', 'no'],
  call: ['callee', 'args'], new: ['callee', 'args'], return: ['value'],
  assign: ['operator', 'target', 'value', 'prefix'], declare: ['kind', 'bindings'],
  block: ['body'], if: ['test', 'yes', 'no'], throw: ['value'],
  expression: ['value'], function: ['name', 'arrow', 'params', 'body'],
  define: ['name', 'arrow', 'params', 'body'], regex: ['pattern', 'flags'],
  object: ['properties'], template: ['strings', 'values'],
  for: ['init', 'test', 'update', 'body'], try: ['body', 'handler', 'finalizer'],
  array: ['elements'], forOf: ['kind', 'binding', 'iterable', 'body'],
  while: ['test', 'body'], break: [], continue: [],
};

function unpack(value) {
  if (Array.isArray(value)) {
    if (value.length > 0 && typeof value[0] === 'string') {
      const op = value[0];
      if (op === 'list') return value.slice(1).map(unpack);
      if (Object.hasOwn(FIELDS, op)) {
        const fields = FIELDS[op];
        if (value.length !== fields.length + 1) throw new Error('Incorrect operand count for ' + op);
        const out = {op};
        for (let i = 0; i < fields.length; i++) out[fields[i]] = unpack(value[i + 1]);
        return out;
      }
    }
    return value.map(unpack);
  }
  if (value !== null && typeof value === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = unpack(v);
    return out;
  }
  return value;
}

function hideData(value) {
  if (Array.isArray(value)) return value.map(hideData);
  if (value !== null && typeof value === 'object') {
    const keys = Object.keys(value);
    if (keys.length === 1 && keys[0] === 'json') {
      return ['jsonData', JSON.stringify(unpack(hideData(value.json)))];
    }
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = hideData(v);
    return out;
  }
  return value;
}

export function decodeModule(doc) {
  if (!doc || typeof doc !== 'object' || doc.format !== 'lm.pseudo/1' || !Array.isArray(doc.body)) {
    throw new Error('invalid lm.pseudo/1 module envelope');
  }
  if (!doc.notation) return doc;
  if (doc.notation === 'positional') {
    const out = {format: doc.format, body: unpack(doc.body)};
    if (typeof doc.entry === 'string') out.entry = doc.entry;
    return out;
  }
  if (doc.notation === 'shared positional') {
    if (!Array.isArray(doc.table)) throw new Error('shared positional requires table array');
    const table = [];
    const expand = (v) => {
      if (Array.isArray(v)) return v.map(expand);
      if (v !== null && typeof v === 'object') {
        const keys = Object.keys(v);
        if (keys.length === 1 && keys[0] === '@') {
          const idx = v['@'];
          if (!Number.isInteger(idx) || idx < 0 || idx >= table.length) {
            throw new Error('invalid forward or out-of-range shared-node index');
          }
          return table[idx];
        }
        const out = {};
        for (const [k, val] of Object.entries(v)) out[k] = expand(val);
        return out;
      }
      return v;
    };
    for (const item of doc.table) table.push(expand(item));
    const body = hideData(expand(doc.body));
    const out = {format: doc.format, body: unpack(body)};
    if (typeof doc.entry === 'string') out.entry = doc.entry;
    return out;
  }
  throw new Error('unknown module notation: ' + doc.notation);
}

export function assembleEntryWindow(layout, allWindows, targetWindowIndex, candidateValues) {
  if (!Array.isArray(candidateValues)) throw new Error('window artifact must be a JSON array');
  const expectedSlots = layout.windows[targetWindowIndex];
  if (candidateValues.length !== expectedSlots.length) {
    throw new Error(`window length mismatch: expected ${expectedSlots.length}, got ${candidateValues.length}`);
  }
  const body = structuredClone(layout.body);
  const tree = {body};
  for (let wi = 0; wi < layout.windows.length; wi++) {
    const slots = layout.windows[wi];
    const vals = wi === targetWindowIndex ? candidateValues : allWindows[wi];
    if (!Array.isArray(vals) || vals.length !== slots.length) throw new Error('window layout mismatch');
    for (let si = 0; si < slots.length; si++) {
      const slot = slots[si];
      let cur = tree;
      for (let pi = 0; pi < slot.path.length - 1; pi++) cur = cur[slot.path[pi]];
      const leaf = slot.path[slot.path.length - 1];
      const existing = cur[leaf];
      if (!existing || typeof existing !== 'object' || existing.slot !== slot.slot) {
        throw new Error('construction slot mismatch at ' + JSON.stringify(slot.path));
      }
      cur[leaf] = vals[si];
    }
  }
  return {format: layout.format, entry: layout.entry, body: unpack(hideData(body))};
}

export function checkSignature(mod, expectedParam) {
  if (!mod || mod.format !== 'lm.pseudo/1' || !Array.isArray(mod.body)) {
    throw new Error('invalid lm.pseudo/1 module');
  }
  const def = mod.body.find(n => n.op === 'define' && n.name === mod.entry);
  if (!def) throw new Error('missing entry definition: ' + mod.entry);
  const params = (def.params || []).map(p => p.name);
  if (params.length !== 1 || params[0] !== expectedParam) {
    throw new Error(`expected single parameter [${expectedParam}], got ${JSON.stringify(params)}`);
  }
}

export function runModule(mod, args, {effects} = {}) {
  const globals = effects ? {effects} : {};
  const loaded = instantiate({entry: mod}, 'entry', {specialize: false, globals});
  return loaded.exports(...args);
}
"""
    return header + "\n" + runtime_tail + "\n" + decoder


LM_COMPILER_DRIVER_MJS = """import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {checkSignature, decodeModule, runModule} from './lm_pseudo_eval.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const entryDoc = JSON.parse(fs.readFileSync(path.join(HERE, 'compiler_entry.ir.json'), 'utf8'));
const helpers = JSON.parse(fs.readFileSync(path.join(HERE, 'compiler_helpers.ir.json'), 'utf8'));
const entryMod = decodeModule(entryDoc);
const compiler = {
  format: 'lm.pseudo/1',
  entry: entryMod.entry || 'mix_0',
  body: [...entryMod.body, ...helpers.body],
};
checkSignature(compiler, 'bindings');

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const targetParam = payload.target_param;
const useWorldEffects = Boolean(payload.world_effects);

const noEffects = {
  read() { throw new Error('filesystem effect forbidden during compilation'); },
  write() { throw new Error('filesystem effect forbidden during compilation'); },
};

const outputs = [];
for (const task of payload.compilations) {
  const target = runModule(compiler, [task.bindings], {effects: noEffects});
  checkSignature(target, targetParam);
  const results = [];
  for (const sample of task.samples) {
    if (useWorldEffects) {
      const trace = [];
      const effects = {
        read(name) {
          if (!/^[a-z][a-z0-9._-]*$/i.test(name)) throw new Error('invalid world file');
          trace.push(['read', name]);
          return fs.readFileSync('/world/' + name, 'utf8');
        },
        write(name, text) {
          if (!/^[a-z][a-z0-9._-]*$/i.test(name)) throw new Error('invalid world file');
          trace.push(['write', name]);
          fs.writeFileSync('/world/' + name, text, 'utf8');
        },
      };
      const args = structuredClone(sample.args);
      const val = runModule(target, args, {effects});
      results.push({result: val, tape: args[0], trace});
    } else if (sample.world_json_file) {
      const doc = JSON.parse(fs.readFileSync('/world/' + sample.world_json_file, 'utf8'));
      const val = runModule(target, [doc]);
      results.push(val === undefined ? {} : {value: val});
    } else {
      const val = runModule(target, sample.args);
      results.push(payload.wrap_undefined ? (val === undefined ? {} : {value: val}) : val);
    }
  }
  outputs.push(results);
}
process.stdout.write(JSON.stringify(outputs) + '\\n');
"""


LM_RESIDUAL_DRIVER_MJS = """import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {checkSignature, decodeModule, runModule} from './lm_pseudo_eval.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const residualDoc = JSON.parse(fs.readFileSync(path.join(HERE, 'residual.ir.json'), 'utf8'));
const target = decodeModule(residualDoc);

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
checkSignature(target, payload.target_param);

const results = [];
for (const sample of payload.samples) {
  if (payload.world_effects) {
    const trace = [];
    const effects = {
      read(name) {
        if (!/^[a-z][a-z0-9._-]*$/i.test(name)) throw new Error('invalid world file');
        trace.push(['read', name]);
        return fs.readFileSync('/world/' + name, 'utf8');
      },
      write(name, text) {
        if (!/^[a-z][a-z0-9._-]*$/i.test(name)) throw new Error('invalid world file');
        trace.push(['write', name]);
        fs.writeFileSync('/world/' + name, text, 'utf8');
      },
    };
    const args = structuredClone(sample.args);
    const val = runModule(target, args, {effects});
    results.push({result: val, tape: args[0], trace});
  } else {
    const val = runModule(target, sample.args);
    results.push(payload.wrap_undefined ? (val === undefined ? {} : {value: val}) : val);
  }
}
process.stdout.write(JSON.stringify(results) + '\\n');
"""


LM_F3_WINDOW_DRIVER_MJS = """import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {assembleEntryWindow, checkSignature, runModule} from './lm_pseudo_eval.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const bundle = JSON.parse(fs.readFileSync(path.join(HERE, 'generator_bundle.json'), 'utf8'));
const helpers = JSON.parse(fs.readFileSync(path.join(HERE, 'compiler_helpers.ir.json'), 'utf8'));
const candidate = JSON.parse(fs.readFileSync(path.join(HERE, 'window.json'), 'utf8'));

const entryMod = assembleEntryWindow(bundle.layout, bundle.all_windows, bundle.target_window, candidate);
const generator = {
  format: 'lm.pseudo/1',
  entry: entryMod.entry || 'mix_0',
  body: [...entryMod.body, ...helpers.body],
};
checkSignature(generator, 'bindings');

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const noEffects = {
  read() { throw new Error('filesystem effect forbidden during generator/compiler stage'); },
  write() { throw new Error('filesystem effect forbidden during generator/compiler stage'); },
};

const outputs = [];
for (const chain of payload.chains) {
  const compiler = runModule(generator, [{program: chain.interpreter}], {effects: noEffects});
  checkSignature(compiler, 'bindings');
  const chainOut = [];
  for (const task of chain.compilations) {
    const target = runModule(compiler, [task.bindings], {effects: noEffects});
    checkSignature(target, chain.target_param);
    const results = [];
    for (const sample of task.samples) {
      if (chain.world_effects) {
        const trace = [];
        const effects = {
          read(name) {
            if (!/^[a-z][a-z0-9._-]*$/i.test(name)) throw new Error('invalid world file');
            trace.push(['read', name]);
            return fs.readFileSync('/world/' + name, 'utf8');
          },
          write(name, text) {
            if (!/^[a-z][a-z0-9._-]*$/i.test(name)) throw new Error('invalid world file');
            trace.push(['write', name]);
            fs.writeFileSync('/world/' + name, text, 'utf8');
          },
        };
        const args = structuredClone(sample.args);
        const val = runModule(target, args, {effects});
        results.push({result: val, tape: args[0], trace});
      } else {
        const val = runModule(target, sample.args);
        results.push(chain.wrap_undefined ? (val === undefined ? {} : {value: val}) : val);
      }
    }
    chainOut.push(results);
  }
  outputs.push(chainOut);
}
process.stdout.write(JSON.stringify(outputs) + '\\n');
"""


# ---------------------------------------------------------------------------
# 2. Pure-Python Flowchart AST parser & interpreter (verified 100% GHC exact)
# ---------------------------------------------------------------------------

FLOWCHART_EVAL_PY = '''"""Pure-Python Flowchart AST parser and evaluator (bit-identical to enotvtapke/partial-evaluator)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VarName:
    name: str


@dataclass(frozen=True)
class Label:
    name: str


@dataclass(frozen=True)
class Program:
    vars: tuple[VarName, ...]
    blocks: tuple[BasicBlock, ...]


@dataclass(frozen=True)
class BasicBlock:
    label: Label
    assigns: tuple[Assignment, ...]
    jump: Any


@dataclass(frozen=True)
class Assignment:
    var: VarName
    expr: Any


@dataclass(frozen=True)
class Goto:
    label: Label


@dataclass(frozen=True)
class If:
    cond: Any
    l1: Label
    l2: Label


@dataclass(frozen=True)
class Return:
    expr: Any


@dataclass(frozen=True)
class IntLiteral:
    v: int


@dataclass(frozen=True)
class BoolLiteral:
    v: bool


@dataclass(frozen=True)
class StringLiteral:
    v: str


@dataclass(frozen=True)
class ListVal:
    items: tuple[Any, ...]


@dataclass(frozen=True)
class ExprVal:
    expr: Any


@dataclass(frozen=True)
class ProgVal:
    prog: Program


@dataclass(frozen=True)
class UnitVal:
    pass


@dataclass(frozen=True)
class EConst:
    val: Any


@dataclass(frozen=True)
class EVar:
    var: VarName


@dataclass(frozen=True)
class EUn:
    op: str
    a: Any


@dataclass(frozen=True)
class EBin:
    op: str
    a: Any
    b: Any


@dataclass(frozen=True)
class ETer:
    op: str
    a: Any
    b: Any
    c: Any


def hs_show_str(s: str) -> str:
    return '"' + s.replace("\\\\", "\\\\\\\\").replace('"', '\\\\"') + '"'


def hs_show(x: Any) -> str:
    if isinstance(x, VarName):
        return f"VarName {hs_show_str(x.name)}"
    if isinstance(x, Label):
        return f"Label {hs_show_str(x.name)}"
    if isinstance(x, Program):
        vs = "[" + ",".join(hs_show(v) for v in x.vars) + "]"
        bs = "[" + ",".join(hs_show(b) for b in x.blocks) + "]"
        return f"Program {vs} {bs}"
    if isinstance(x, BasicBlock):
        as_ = "[" + ",".join(hs_show(a) for a in x.assigns) + "]"
        return f"BasicBlock ({hs_show(x.label)}) {as_} ({hs_show(x.jump)})"
    if isinstance(x, Assignment):
        return f"Assignment ({hs_show(x.var)}) ({hs_show(x.expr)})"
    if isinstance(x, Goto):
        return f"Goto ({hs_show(x.label)})"
    if isinstance(x, If):
        return f"If ({hs_show(x.cond)}) ({hs_show(x.l1)}) ({hs_show(x.l2)})"
    if isinstance(x, Return):
        return f"Return ({hs_show(x.expr)})"
    if isinstance(x, IntLiteral):
        return f"IntLiteral ({x.v})" if x.v < 0 else f"IntLiteral {x.v}"
    if isinstance(x, BoolLiteral):
        return f"BoolLiteral {'True' if x.v else 'False'}"
    if isinstance(x, StringLiteral):
        return f"StringLiteral {hs_show_str(x.v)}"
    if isinstance(x, ListVal):
        return "List [" + ",".join(hs_show(i) for i in x.items) + "]"
    if isinstance(x, ExprVal):
        return f"Expr ({hs_show(x.expr)})"
    if isinstance(x, ProgVal):
        return f"Prog ({hs_show(x.prog)})"
    if isinstance(x, UnitVal):
        return "Unit"
    if isinstance(x, EConst):
        return "Constant Unit" if isinstance(x.val, UnitVal) else f"Constant ({hs_show(x.val)})"
    if isinstance(x, EVar):
        return f"Var ({hs_show(x.var)})"
    if isinstance(x, EUn):
        return f"{x.op} ({hs_show(x.a)})"
    if isinstance(x, EBin):
        return f"{x.op} ({hs_show(x.a)}) ({hs_show(x.b)})"
    if isinstance(x, ETer):
        return f"{x.op} ({hs_show(x.a)}) ({hs_show(x.b)}) ({hs_show(x.c)})"
    raise TypeError(f"cannot hs_show {type(x)}")


def _tokenize(src: str) -> list[tuple[str, str]]:
    out = []
    pos, n = 0, len(src)
    while pos < n:
        while pos < n and src[pos].isspace():
            pos += 1
        if pos >= n:
            break
        c = src[pos]
        if c in "()[],":
            out.append((c, c))
            pos += 1
        elif c == '"':
            j = pos + 1
            buf = []
            while j < n and src[j] != '"':
                if src[j] == "\\\\":
                    j += 1
                    if j >= n:
                        raise ValueError("unterminated escape")
                    esc = src[j]
                    buf.append({"n": "\\n", "t": "\\t", "r": "\\r"}.get(esc, esc))
                else:
                    buf.append(src[j])
                j += 1
            if j >= n:
                raise ValueError("unterminated string")
            out.append(("STR", "".join(buf)))
            pos = j + 1
        elif c.isdigit() or (c == "-" and pos + 1 < n and src[pos + 1].isdigit()):
            j = pos + 1
            while j < n and src[j].isdigit():
                j += 1
            out.append(("INT", src[pos:j]))
            pos = j
        elif c.isalpha() or c == "_":
            j = pos + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            out.append(("ID", src[pos:j]))
            pos = j
        else:
            raise ValueError(f"unexpected char {c!r} at {pos}")
    return out


class Parser:
    def __init__(self, toks: list[tuple[str, str]]):
        self.toks = toks
        self.pos = 0

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def next(self):
        if self.pos >= len(self.toks):
            raise ValueError("unexpected EOF")
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def expect(self, kind: str) -> str:
        k, v = self.next()
        if k != kind:
            raise ValueError(f"expected {kind}, got {(k, v)} at tok {self.pos}")
        return v

    def parse_list(self, fn):
        self.expect("[")
        items = []
        if self.peek() and self.peek()[0] != "]":
            items.append(fn())
            while self.peek() and self.peek()[0] == ",":
                self.next()
                items.append(fn())
        self.expect("]")
        return tuple(items)

    def parens(self, fn):
        if self.peek() and self.peek()[0] == "(":
            self.next()
            res = fn()
            self.expect(")")
            return res
        return fn()

    def parse_varname(self) -> VarName:
        def inner():
            if self.expect("ID") != "VarName":
                raise ValueError("expected VarName")
            return VarName(self.expect("STR"))
        return self.parens(inner)

    def parse_label(self) -> Label:
        def inner():
            if self.expect("ID") != "Label":
                raise ValueError("expected Label")
            return Label(self.expect("STR"))
        return self.parens(inner)

    def parse_program(self) -> Program:
        def inner():
            if self.expect("ID") != "Program":
                raise ValueError("expected Program")
            return Program(self.parse_list(self.parse_varname), self.parse_list(self.parse_block))
        return self.parens(inner)

    def parse_block(self) -> BasicBlock:
        def inner():
            if self.expect("ID") != "BasicBlock":
                raise ValueError("expected BasicBlock")
            return BasicBlock(self.parse_label(), self.parse_list(self.parse_assignment), self.parse_jump())
        return self.parens(inner)

    def parse_assignment(self) -> Assignment:
        def inner():
            if self.expect("ID") != "Assignment":
                raise ValueError("expected Assignment")
            return Assignment(self.parse_varname(), self.parse_expr())
        return self.parens(inner)

    def parse_jump(self):
        def inner():
            tag = self.expect("ID")
            if tag == "Goto":
                return Goto(self.parse_label())
            if tag == "Return":
                return Return(self.parse_expr())
            if tag == "If":
                return If(self.parse_expr(), self.parse_label(), self.parse_label())
            raise ValueError(f"unexpected jump {tag}")
        return self.parens(inner)

    def parse_value(self):
        def inner():
            tag = self.expect("ID")
            if tag == "IntLiteral":
                if self.peek() and self.peek()[0] == "(":
                    self.next()
                    v = int(self.expect("INT"))
                    self.expect(")")
                    return IntLiteral(v)
                return IntLiteral(int(self.expect("INT")))
            if tag == "BoolLiteral":
                return BoolLiteral(self.expect("ID") == "True")
            if tag == "StringLiteral":
                return StringLiteral(self.expect("STR"))
            if tag == "List":
                return ListVal(self.parse_list(self.parse_value))
            if tag == "Expr":
                return ExprVal(self.parse_expr())
            if tag == "Prog":
                return ProgVal(self.parse_program())
            if tag == "Unit":
                return UnitVal()
            raise ValueError(f"unexpected value {tag}")
        return self.parens(inner)

    def parse_expr(self):
        def inner():
            tag = self.expect("ID")
            if tag == "Constant":
                return EConst(self.parse_value())
            if tag == "Var":
                return EVar(self.parse_varname())
            if tag in ("Hd", "Tl", "ToLabel", "ProgLiveVariables"):
                return EUn(tag, self.parse_expr())
            if tag in (
                "Plus", "Eq", "Cons", "SuffixFrom", "Lookup", "Member",
                "Commands", "Eval", "Reduce", "IsStatic", "TraceExpr",
                "CompressLabels", "Or", "DynamicLabels", "FilterKeys",
            ):
                return EBin(tag, self.parse_expr(), self.parse_expr())
            if tag in ("Insert", "DescrToProg"):
                return ETer(tag, self.parse_expr(), self.parse_expr(), self.parse_expr())
            raise ValueError(f"unexpected expr {tag}")
        return self.parens(inner)


def parse_value(s: str):
    p = Parser(_tokenize(s))
    v = p.parse_value()
    if p.pos != len(p.toks):
        raise ValueError(f"trailing tokens at {p.pos}/{len(p.toks)}")
    return v


def expr_vars(e) -> list[VarName]:
    if isinstance(e, EConst):
        return []
    if isinstance(e, EVar):
        return [e.var]
    if isinstance(e, EUn):
        return expr_vars(e.a)
    if isinstance(e, EBin):
        return expr_vars(e.b) if e.op == "TraceExpr" else expr_vars(e.a) + expr_vars(e.b)
    if isinstance(e, ETer):
        return expr_vars(e.a) + expr_vars(e.b) + expr_vars(e.c)
    raise TypeError(e)


def expr_is_static(e, static_vars: list[VarName]) -> bool:
    it = iter(sorted(v.name for v in static_vars))
    return all(x in it for x in sorted(v.name for v in expr_vars(e)))


def program_static_vars(prog: Program, static_init: list[str]) -> ListVal:
    all_vs = sorted({v.name for v in prog.vars} | {a.var.name for b in prog.blocks for a in b.assigns})
    dyn = sorted(set(v.name for v in prog.vars) - set(static_init))
    while True:
        dyn_set = set(dyn)
        added = set(dyn)
        for b in prog.blocks:
            for a in b.assigns:
                if any(v.name in dyn_set for v in expr_vars(a.expr)):
                    added.add(a.var.name)
        dyn2 = sorted(added)
        if dyn2 == dyn:
            break
        dyn = dyn2
    return ListVal(tuple(StringLiteral(v) for v in all_vs if v not in set(dyn)))


def live_variables(prog: Program) -> dict[Label, list[VarName]]:
    points = []
    for b in prog.blocks:
        lab, n = b.label, len(b.assigns)
        for i, a in enumerate(b.assigns):
            points.append(((lab, i), [a.var.name], sorted({v.name for v in expr_vars(a.expr)}), [(lab, i + 1)]))
        if isinstance(b.jump, Goto):
            points.append(((lab, n), [], [], [(b.jump.label, 0)]))
        elif isinstance(b.jump, If):
            points.append(((lab, n), [], sorted({v.name for v in expr_vars(b.jump.cond)}), [(b.jump.l1, 0), (b.jump.l2, 0)]))
        elif isinstance(b.jump, Return):
            points.append(((lab, n), [], sorted({v.name for v in expr_vars(b.jump.expr)}), []))
    live_map: dict[tuple[Label, int], list[str]] = {}
    while True:
        new_map = dict(live_map)
        for pid, defs, refs, succs in reversed(points):
            rem = sorted({v for s in succs for v in new_map.get(s, [])})
            for d in defs:
                if d in rem:
                    rem.remove(d)
            for r in refs:
                if r not in rem:
                    rem.append(r)
            new_map[pid] = rem
        if new_map == live_map:
            break
        live_map = new_map
    return {pid[0]: [VarName(v) for v in vs] for pid, vs in live_map.items() if pid[1] == 0}


def _to_varnames(val) -> list[VarName]:
    if not isinstance(val, ListVal):
        raise ValueError("expected List of varnames")
    out = []
    for x in val.items:
        if not isinstance(x, StringLiteral):
            raise ValueError("expected StringLiteral varname")
        out.append(VarName(x.v))
    return out


def _to_pair(val):
    if not isinstance(val, ListVal) or len(val.items) != 2:
        raise ValueError("expected 2-element List pair")
    return val.items[0], val.items[1]


def eval_un(op: str, x):
    if op == "Hd":
        if not isinstance(x, ListVal) or not x.items:
            raise ValueError("hd")
        return x.items[0]
    if op == "Tl":
        if not isinstance(x, ListVal) or not x.items:
            raise ValueError("tl")
        return ListVal(x.items[1:])
    if op == "ToLabel":
        return StringLiteral(hs_show(x))
    if op == "ProgLiveVariables":
        if not isinstance(x, ProgVal):
            raise ValueError("progLiveVariables")
        return ListVal(tuple(
            ListVal((StringLiteral(lab.name), ListVal(tuple(StringLiteral(v.name) for v in vs))))
            for lab, vs in live_variables(x.prog).items()
        ))
    raise ValueError(f"unknown unop {op}")


def eval_bin(op: str, x, y):
    if op == "Plus":
        return IntLiteral(x.v + y.v)
    if op == "Eq":
        return BoolLiteral(x == y)
    if op == "Or":
        return BoolLiteral(x.v or y.v)
    if op == "Cons":
        if not isinstance(y, ListVal):
            raise ValueError("cons")
        return ListVal((x,) + y.items)
    if op == "SuffixFrom":
        if not isinstance(x, ListVal) or not isinstance(y, IntLiteral):
            raise ValueError("suffixFrom")
        return ListVal(x.items[y.v:])
    if op == "Member":
        if not isinstance(x, ListVal):
            raise ValueError("member")
        return BoolLiteral(y in x.items)
    if op == "Lookup":
        if not isinstance(x, ListVal):
            raise ValueError("lookup")
        for item in x.items:
            k, v = _to_pair(item)
            if k == y:
                return v
        return UnitVal()
    if op == "Commands":
        if not isinstance(x, ProgVal) or not isinstance(y, StringLiteral):
            raise ValueError("commands")
        target = Label(y.v)
        for b in x.prog.blocks:
            if b.label == target:
                cmds = [ListVal((StringLiteral("assign"), StringLiteral(a.var.name), ExprVal(a.expr))) for a in b.assigns]
                j = b.jump
                if isinstance(j, Goto):
                    cmds.append(ListVal((StringLiteral("goto"), StringLiteral(j.label.name))))
                elif isinstance(j, If):
                    cmds.append(ListVal((StringLiteral("if"), ExprVal(j.cond), StringLiteral(j.l1.name), StringLiteral(j.l2.name))))
                elif isinstance(j, Return):
                    cmds.append(ListVal((StringLiteral("return"), ExprVal(j.expr))))
                return ListVal(tuple(cmds))
        raise ValueError(f"missing block {y.v}")
    if op == "IsStatic":
        if not isinstance(x, ExprVal):
            raise ValueError("isStatic")
        return BoolLiteral(expr_is_static(x.expr, _to_varnames(y)))
    if op == "DynamicLabels":
        if not isinstance(x, ProgVal):
            raise ValueError("dynamicLabels")
        sv = _to_varnames(y)
        labs = {"init"}
        for b in x.prog.blocks:
            if isinstance(b.jump, If) and not expr_is_static(b.jump.cond, sv):
                labs.add(b.jump.l1.name)
                labs.add(b.jump.l2.name)
        return ListVal(tuple(StringLiteral(l) for l in sorted(labs)))
    if op == "CompressLabels":
        if not isinstance(x, StringLiteral) or not isinstance(y, ProgVal):
            raise ValueError("compressLabels")
        counter = [0]
        mapping = {Label(x.v): Label("init")}

        def comp(lab: Label) -> Label:
            if lab in mapping:
                return mapping[lab]
            nl = Label(f"l{counter[0]}")
            counter[0] += 1
            mapping[lab] = nl
            return nl

        new_blocks = []
        for b in y.prog.blocks:
            nl = comp(b.label)
            j = b.jump
            nj = Goto(comp(j.label)) if isinstance(j, Goto) else (If(j.cond, comp(j.l1), comp(j.l2)) if isinstance(j, If) else j)
            new_blocks.append(BasicBlock(nl, b.assigns, nj))
        return ProgVal(Program(y.prog.vars, tuple(new_blocks)))
    if op == "FilterKeys":
        if not isinstance(x, ListVal) or not isinstance(y, ListVal):
            raise ValueError("filterKeys")
        out = []
        for item in x.items:
            a, b = _to_pair(item)
            if a in y.items:
                out.append(ListVal((a, b)))
        return ListVal(tuple(out))
    if op == "Reduce":
        if not isinstance(x, ExprVal) or not isinstance(y, ListVal):
            raise ValueError("reduce")
        env = {}
        for item in y.items:
            k, v = _to_pair(item)
            if not isinstance(k, StringLiteral):
                raise ValueError("reduce var key")
            env[VarName(k.v)] = v
        return ExprVal(reduce_expr(x.expr, env))
    if op == "Eval":
        res = eval_bin("Reduce", x, y)
        if not isinstance(res, ExprVal) or not isinstance(res.expr, EConst):
            raise ValueError(f"NotReducedExpressionEvaluation: {res}")
        return res.expr.val
    raise ValueError(f"unknown binop {op}")


def eval_ter(op: str, x, y, z):
    if op == "Insert":
        if not isinstance(x, ListVal):
            raise ValueError("insert")
        items = list(x.items)
        for i, item in enumerate(items):
            if isinstance(item, ListVal) and len(item.items) == 2 and item.items[0] == y:
                items[i] = ListVal((y, z))
                return ListVal(tuple(items))
        items.append(ListVal((y, z)))
        return ListVal(tuple(items))
    if op == "DescrToProg":
        if not isinstance(x, ProgVal) or not isinstance(y, ListVal) or not isinstance(z, ListVal):
            raise ValueError("descrToProg")
        st_vars = []
        for item in y.items:
            k, _ = _to_pair(item)
            if not isinstance(k, StringLiteral):
                raise ValueError("toVars")
            st_vars.append(VarName(k.v))
        all_vars = list(x.prog.vars)
        it = iter(all_vars)
        if not all(sv in it for sv in st_vars):
            raise ValueError(f"InvalidStaticVars {st_vars}")
        rem_vars = list(all_vars)
        for sv in st_vars:
            if sv in rem_vars:
                rem_vars.remove(sv)
        blocks = []
        for blk_val in reversed(z.items):
            if not isinstance(blk_val, ListVal) or len(blk_val.items) < 2:
                raise ValueError("commandToBlock")
            head, tail_assigns, lab_val = blk_val.items[0], blk_val.items[1:-1], blk_val.items[-1]
            if not isinstance(head, ListVal) or not head.items or not isinstance(head.items[0], StringLiteral):
                raise ValueError("commandToJump")
            jt = head.items[0].v
            if jt == "return" and len(head.items) == 2 and isinstance(head.items[1], ExprVal):
                jmp = Return(head.items[1].expr)
            elif jt == "goto" and len(head.items) == 2 and isinstance(head.items[1], StringLiteral):
                jmp = Goto(Label(head.items[1].v))
            elif jt == "if" and len(head.items) == 4 and isinstance(head.items[1], ExprVal):
                jmp = If(head.items[1].expr, Label(head.items[2].v), Label(head.items[3].v))
            else:
                raise ValueError(f"bad jump {head}")
            assigns = []
            for av in reversed(tail_assigns):
                if not isinstance(av, ListVal) or len(av.items) != 3 or av.items[0] != StringLiteral("assign"):
                    raise ValueError(f"bad assign {av}")
                assigns.append(Assignment(VarName(av.items[1].v), av.items[2].expr))
            blocks.append(BasicBlock(Label(hs_show(lab_val)), tuple(assigns), jmp))
        return ProgVal(Program(tuple(rem_vars), tuple(blocks)))
    raise ValueError(f"unknown terop {op}")


def reduce_expr(e, env: dict[VarName, Any]):
    if isinstance(e, EConst):
        return e
    if isinstance(e, EVar):
        return EConst(env[e.var]) if e.var in env else e
    if isinstance(e, EUn):
        a = reduce_expr(e.a, env)
        return EConst(eval_un(e.op, a.val)) if isinstance(a, EConst) else EUn(e.op, a)
    if isinstance(e, EBin):
        if e.op == "TraceExpr":
            reduce_expr(e.a, env)
            return reduce_expr(e.b, env)
        a, b = reduce_expr(e.a, env), reduce_expr(e.b, env)
        return EConst(eval_bin(e.op, a.val, b.val)) if isinstance(a, EConst) and isinstance(b, EConst) else EBin(e.op, a, b)
    if isinstance(e, ETer):
        a, b, c = reduce_expr(e.a, env), reduce_expr(e.b, env), reduce_expr(e.c, env)
        return EConst(eval_ter(e.op, a.val, b.val, c.val)) if isinstance(a, EConst) and isinstance(b, EConst) and isinstance(c, EConst) else ETer(e.op, a, b, c)
    raise TypeError(e)


def eval_expr(e, env: dict[VarName, Any]):
    r = reduce_expr(e, env)
    if not isinstance(r, EConst):
        raise ValueError(f"NotReducedExpressionEvaluation: {hs_show(r)}")
    return r.val


def interpret_values(prog: Program, values: list[Any], max_steps: int = 200_000):
    if len(prog.vars) != len(values):
        raise ValueError(f"arity mismatch: expected {len(prog.vars)}, got {len(values)}")
    if not prog.blocks:
        raise ValueError("EmptyProgram")
    env = dict(zip(prog.vars, values))
    blocks = {b.label: b for b in prog.blocks}
    cur = prog.blocks[0]
    steps = 0
    while True:
        steps += 1
        if steps > max_steps:
            raise ValueError("step limit exceeded")
        for a in cur.assigns:
            env[a.var] = eval_expr(a.expr, env)
        j = cur.jump
        if isinstance(j, Goto):
            if j.label not in blocks:
                raise ValueError(f"UndefinedLabel {j.label}")
            cur = blocks[j.label]
        elif isinstance(j, Return):
            return eval_expr(j.expr, env)
        elif isinstance(j, If):
            cv = eval_expr(j.cond, env)
            if not isinstance(cv, BoolLiteral):
                raise ValueError(f"non-bool if cond {cv}")
            nxt = j.l1 if cv.v else j.l2
            if nxt not in blocks:
                raise ValueError(f"UndefinedLabel {nxt}")
            cur = blocks[nxt]
        else:
            raise ValueError(f"bad jump {j}")
'''


FLOWCHART_F2_DRIVER_PY = '''import json
import sys
from pathlib import Path

from flowchart_eval import IntLiteral, ListVal, ProgVal, StringLiteral, interpret_values, parse_value

HERE = Path(__file__).resolve().parent
compiler_val = parse_value((HERE / "compiler.prog").read_text(encoding="utf-8").strip())
if not isinstance(compiler_val, ProgVal) or len(compiler_val.prog.vars) != 1:
    raise SystemExit("compiler.prog must be a Prog accepting one dynamic binding list (vs0)")

payload = json.loads(sys.stdin.read())
guest_bindings = parse_value(payload["guest_bindings"])
target_val = interpret_values(compiler_val.prog, [guest_bindings])
if not isinstance(target_val, ProgVal) or len(target_val.prog.vars) != 1:
    raise SystemExit("emitted target must be a Prog accepting one dynamic tape argument")

results = []
for tape in payload["tapes"]:
    tape_val = ListVal(tuple(IntLiteral(x) for x in tape))
    out = interpret_values(target_val.prog, [tape_val])
    if not isinstance(out, ListVal) or not all(isinstance(x, IntLiteral) for x in out.items):
        raise SystemExit(f"expected IntLiteral list tape output, got {out}")
    results.append([x.v for x in out.items])

sys.stdout.write(json.dumps(results) + "\\n")
'''


FLOWCHART_F3_WINDOW_DRIVER_PY = '''import json
import re
import sys
from pathlib import Path

from flowchart_eval import IntLiteral, ListVal, ProgVal, hs_show, interpret_values, parse_value

HERE = Path(__file__).resolve().parent
bundle = json.loads((HERE / "f3_bundle.json").read_text(encoding="utf-8"))
candidate_lines = (HERE / "window.blocks").read_text(encoding="utf-8").strip().splitlines()

target_idx = bundle["target_window"]
expected_labels = bundle["layout"]["windows"][target_idx]
actual_labels = []
for line in candidate_lines:
    m = re.match(r'^BasicBlock \\(Label "([^"]+)"\\) ', line)
    if not m:
        raise SystemExit("window.blocks line is not a canonical Flowchart BasicBlock")
    actual_labels.append(m.group(1))
if actual_labels != expected_labels:
    raise SystemExit(f"block label/order mismatch: expected {expected_labels}, got {actual_labels}")

all_blocks = []
for idx, labels in enumerate(bundle["layout"]["windows"]):
    lines = candidate_lines if idx == target_idx else bundle["all_windows"][idx]
    all_blocks.extend(lines)

f3_src = f"Prog (Program {bundle['layout']['variables']} [{','.join(all_blocks)}])"
f3_val = parse_value(f3_src)
if not isinstance(f3_val, ProgVal) or len(f3_val.prog.vars) != 1:
    raise SystemExit("assembled f3.prog must accept one dynamic binding list")

payload = json.loads(sys.stdin.read())
compiler_bindings = parse_value(bundle["compiler_bindings"])
guest_bindings = parse_value(bundle["guest_bindings"])

if payload.get("self_apply"):
    gen_bindings = parse_value(bundle["generator_bindings"])
    f3_self = interpret_values(f3_val.prog, [gen_bindings])
    if not isinstance(f3_self, ProgVal) or hs_show(f3_self) != f3_src:
        raise SystemExit("F3 self-application did not reproduce the compiler generator")
    active_gen = f3_self.prog
else:
    active_gen = f3_val.prog

compiler_val = interpret_values(active_gen, [compiler_bindings])
if not isinstance(compiler_val, ProgVal) or len(compiler_val.prog.vars) != 1:
    raise SystemExit("F3 generator did not emit a 1-arg compiler Prog")

target_val = interpret_values(compiler_val.prog, [guest_bindings])
if not isinstance(target_val, ProgVal) or len(target_val.prog.vars) != 1:
    raise SystemExit("F3->F2 compiler did not emit a 1-arg target Prog")

results = []
for tape in payload["tapes"]:
    tape_val = ListVal(tuple(IntLiteral(x) for x in tape))
    out = interpret_values(target_val.prog, [tape_val])
    if not isinstance(out, ListVal) or not all(isinstance(x, IntLiteral) for x in out.items):
        raise SystemExit(f"expected IntLiteral list output, got {out}")
    results.append([x.v for x in out.items])

sys.stdout.write(json.dumps(results) + "\\n")
'''


# ---------------------------------------------------------------------------
# 3. Task Builders for each Real-OSS Engine Family
# ---------------------------------------------------------------------------

def _cli_case(stdin_obj: Any, expected_stdout_obj: Any, *, files: dict[str, bytes] | None = None,
              expected_files: dict[str, bytes] | None = None) -> dict[str, Any]:
    in_files = files or {}
    out_files = expected_files if expected_files is not None else in_files
    init_sha = world_digest(in_files)
    final_sha = init_sha if out_files is in_files else world_digest(out_files)
    case: dict[str, Any] = {
        "stdin": b64_json(stdin_obj),
        "initial_world_sha256": init_sha,
        "stdout_codec": "json",
        "expected": {
            "exit": 0,
            "stdout": b64_json(expected_stdout_obj),
            "stderr": "",
            "world_sha256": final_sha,
        },
    }
    if in_files:
        case["files"] = {k: b64_bytes(v) for k, v in in_files.items()}
    return case


def _encode_entry_doc(mod: dict[str, Any]) -> dict[str, Any]:
    return encode_shared({"format": mod["format"], "entry": mod["entry"], "body": [mod["body"][0]]})


def _helpers_doc(mod: dict[str, Any]) -> dict[str, Any]:
    return {"format": mod["format"], "body": mod["body"][1:]}


def _lm_mix_js_contract() -> dict[str, Any]:
    return {
        "language": "javascript",
        "entry": "driver.mjs",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }


def _flowchart_py_contract() -> dict[str, Any]:
    return {
        "language": "python",
        "entry": "driver.py",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }


def _build_lm_compiler_task(
    *,
    task_id: str,
    split: str,
    projection: str,
    stage: str,
    engine_family: str,
    lineage: str,
    oss_repo: str,
    oss_commit: str,
    oss_license: str,
    provenance: list[dict[str, Any]],
    mix_source: str,
    interpreter_mod: dict[str, Any],
    compiler_mod: dict[str, Any],
    target_param: str,
    public_cases: list[dict[str, Any]],
    private_cases: list[dict[str, Any]],
    eval_mjs: str,
    prompt_intro: str,
    mechanistic_trace: str,
    negative_compiler_mod: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    entry_doc = _encode_entry_doc(compiler_mod)
    interp_doc = encode_shared(interpreter_mod)
    workspace_files = {
        "mix.js": mix_source,
        "interpreter.ir.json": wire(interp_doc) + "\n",
    }
    starter_files = {
        "driver.mjs": LM_COMPILER_DRIVER_MJS,
        "lm_pseudo_eval.mjs": eval_mjs,
        "compiler_helpers.ir.json": wire(_helpers_doc(compiler_mod)) + "\n",
    }
    prompt = (
        prompt_intro
        + " Write ONLY the specialized compiler entry module to dst://compiler_entry.ir.json "
        + "(prefer repo.edit with json_content). The read-only dst://compiler_helpers.ir.json "
        + "supplies the remaining shared lm.mix helper procedures, and dst://driver.mjs combines "
        + "your compiler entry with those helpers and executes your compiler on real OSS guest "
        + f"programs (each emitted standalone residual must export a single '{target_param}' parameter). "
        + "Format: shared positional or positional lm.pseudo/1 module with entry \"mix_0\" exporting "
        + "a single-argument procedure accepting bindings.\n\n"
        + module_reference(compact_data=True) + "\n" + SHARED_POS_REFERENCE
    )
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "operator": projection,
        "projection": projection,
        "stage": stage,
        "engine_family": engine_family,
        "track": "futamura_f23_interactive",
        "language": "javascript",
        "source_language": "lm.pseudo/1",
        "source_files": sorted(workspace_files),
        "source_entry": "interpreter.ir.json",
        "lineage": lineage,
        "oss_repo": oss_repo,
        "oss_commit": oss_commit,
        "oss_license": oss_license,
        "provenance": provenance,
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_contract": _lm_mix_js_contract(),
            "target_starter_files": starter_files,
            "target_edit_files": ["compiler_entry.ir.json"],
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }
    ref = {
        "edit_file": "compiler_entry.ir.json",
        "json_content": entry_doc,
        "mechanistic_trace": mechanistic_trace,
        "submit_text": f"Submit the verified {projection} compiler entry for {lineage}.",
    }
    neg_doc = _encode_entry_doc(negative_compiler_mod) if negative_compiler_mod is not None else {
        "format": "lm.pseudo/1",
        "entry": "mix_0",
        "body": [{"op": "define", "name": "mix_0", "arrow": False, "params": [{"name": "bindings"}],
                  "body": {"op": "block", "body": [{"op": "return", "value": {"op": "literal", "value": None}}]}}],
    }
    neg = {"edit_file": "compiler_entry.ir.json", "json_content": neg_doc}
    return row, ref, neg


def _build_lm_residual_task(
    *,
    task_id: str,
    split: str,
    engine_family: str,
    lineage: str,
    oss_repo: str,
    oss_commit: str,
    oss_license: str,
    provenance: list[dict[str, Any]],
    compiler_mod: dict[str, Any],
    guest_desc: Any,
    bindings_obj: dict[str, Any],
    residual_mod: dict[str, Any],
    wrong_residual_mod: dict[str, Any],
    target_param: str,
    public_cases: list[dict[str, Any]],
    private_cases: list[dict[str, Any]],
    eval_mjs: str,
    prompt_intro: str,
    mechanistic_trace: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    comp_entry_doc = _encode_entry_doc(compiler_mod)
    res_doc = encode_shared(residual_mod)
    workspace_files = {
        "compiler_entry.ir.json": wire(comp_entry_doc) + "\n",
        "guest.json": json.dumps(guest_desc, indent=2, ensure_ascii=False) + "\n",
        "bindings.json": wire(bindings_obj) + "\n",
    }
    starter_files = {
        "driver.mjs": LM_RESIDUAL_DRIVER_MJS,
        "lm_pseudo_eval.mjs": eval_mjs,
    }
    prompt = (
        prompt_intro
        + " Write the standalone executable residual module to dst://residual.ir.json "
        + "(prefer repo.edit with json_content). The residual must run with the compiler and "
        + f"interpreter absent and export a single-argument procedure accepting '{target_param}'.\n\n"
        + module_reference(compact_data=True) + "\n" + SHARED_POS_REFERENCE
    )
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "operator": "F2",
        "projection": "F2",
        "stage": "compiler_application",
        "engine_family": engine_family,
        "track": "futamura_f23_interactive",
        "language": "javascript",
        "source_language": "lm.pseudo/1",
        "source_files": sorted(workspace_files),
        "source_entry": "bindings.json",
        "lineage": lineage,
        "oss_repo": oss_repo,
        "oss_commit": oss_commit,
        "oss_license": oss_license,
        "provenance": provenance,
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_contract": _lm_mix_js_contract(),
            "target_starter_files": starter_files,
            "target_edit_files": ["residual.ir.json"],
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }
    ref = {
        "edit_file": "residual.ir.json",
        "json_content": res_doc,
        "mechanistic_trace": mechanistic_trace,
        "submit_text": f"Submit the verified F2-compiled residual for {lineage}.",
    }
    neg = {"edit_file": "residual.ir.json", "json_content": encode_shared(wrong_residual_mod)}
    return row, ref, neg


def _build_lm_f3_window_task(
    *,
    task_id: str,
    split: str,
    engine_family: str,
    lineage: str,
    oss_repo: str,
    oss_commit: str,
    oss_license: str,
    provenance: list[dict[str, Any]],
    mix_source: str,
    generator_mod: dict[str, Any],
    layout: dict[str, Any],
    all_windows: list[list[Any]],
    window_index: int,
    public_cases: list[dict[str, Any]],
    private_cases: list[dict[str, Any]],
    eval_mjs: str,
    prompt_intro: str,
    mechanistic_trace: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    requested_slots = layout["windows"][window_index]
    skeleton_only = {k: layout[k] for k in ("format", "entry", "body")}
    workspace_files = {
        "mix.js": mix_source,
        "generator_skeleton.json": wire(skeleton_only) + "\n",
        "requested_slots.json": wire(requested_slots) + "\n",
    }
    starter_files = {
        "driver.mjs": LM_F3_WINDOW_DRIVER_MJS,
        "lm_pseudo_eval.mjs": eval_mjs,
        "compiler_helpers.ir.json": wire(_helpers_doc(generator_mod)) + "\n",
        "generator_bundle.json": wire({
            "layout": layout,
            "all_windows": [
                None if i == window_index else w
                for i, w in enumerate(all_windows)
            ],
            "target_window": window_index,
        }) + "\n",
    }
    prompt = (
        prompt_intro
        + " Write ONLY a JSON array containing the exact values for the slots listed in "
        + "src://requested_slots.json (in order) to dst://window.json (prefer repo.edit with "
        + "json_content). Inside positional fragments, {\"json\":VALUE} denotes [\"jsonData\",STRING] "
        + "where STRING is VALUE decoded from positional notation and serialized as compact JSON. "
        + "dst://driver.mjs assembles the complete F3 compiler generator G from your window and runs "
        + "the full 3-stage Futamura chain G({program: I}) -> compiler C -> residual T -> native verification.\n\n"
        + module_reference(compact_data=True)
    )
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "operator": "F3",
        "projection": "F3",
        "stage": "generator_self_application",
        "engine_family": engine_family,
        "track": "futamura_f23_interactive",
        "language": "javascript",
        "source_language": "javascript",
        "source_files": sorted(workspace_files),
        "source_entry": "requested_slots.json",
        "lineage": lineage,
        "oss_repo": oss_repo,
        "oss_commit": oss_commit,
        "oss_license": oss_license,
        "provenance": provenance,
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_contract": _lm_mix_js_contract(),
            "target_starter_files": starter_files,
            "target_edit_files": ["window.json"],
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }
    answer = all_windows[window_index]
    ref = {
        "edit_file": "window.json",
        "json_content": answer,
        "mechanistic_trace": mechanistic_trace,
        "submit_text": f"Submit verified F3 compiler-generator window {window_index:02d}.",
    }
    # Negative control: replace every slot with a null literal node
    neg_answer = [["literal", None] for _ in answer]
    neg = {"edit_file": "window.json", "json_content": neg_answer}
    return row, ref, neg


# ---------------------------------------------------------------------------
# 4. Build All 21 Train + 7 Dev Real-OSS Interactive F2/F3 Tasks
# ---------------------------------------------------------------------------

def build_all_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
                               list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    eval_mjs = build_lm_pseudo_eval_mjs()

    # Load pinned real-OSS datasets & receipts
    pure_mix_src = subprocess.check_output(
        ["git", "show", f"{PURE_MIX_REV}:tools/futamura/lm_mix/mix.js"],
        cwd=REPO_ROOT,
        timeout=15,
    ).decode("utf-8")
    eff_mix_src = (REPO_ROOT / "tools/futamura/lm_mix/mix.js").read_text(encoding="utf-8")

    t_dir = REPO_ROOT / "runs/lm-mix-transfer"
    t_report = json.loads((t_dir / "report.json").read_text(encoding="utf-8"))
    t_cases = json.loads((t_dir / "cases.private.json").read_text(encoding="utf-8"))

    def load_t(name: str) -> dict[str, Any]:
        return json.loads((t_dir / f"{name}.ir.json").read_text(encoding="utf-8"))

    pure_gen = load_t("generator")
    jed_interp = load_t("jed-interpreter")
    jed_f2 = load_t("jed-f2-compiler")
    jl_interp = load_t("jsonlogic-interpreter")
    jl_f2 = load_t("jsonlogic-f2-compiler")

    p_dir = REPO_ROOT / "runs/futamura-property-projections"
    p_report = json.loads((p_dir / "report.json").read_text(encoding="utf-8"))
    expr_interp = json.loads((p_dir / "expr-interpreter.ir.json").read_text(encoding="utf-8"))
    expr_f2 = json.loads((p_dir / "expr-f2-compiler.ir.json").read_text(encoding="utf-8"))
    dlv_interp = json.loads((p_dir / "dlv-interpreter.ir.json").read_text(encoding="utf-8"))
    dlv_f2 = json.loads((p_dir / "dlv-f2-compiler.ir.json").read_text(encoding="utf-8"))

    bf_dir = REPO_ROOT / "runs/futamura-effect-course/lm-mix/native"
    bf_obs = json.loads((bf_dir / "observed.json").read_text(encoding="utf-8"))
    bf_interp = json.loads((bf_dir / "interpreter.json").read_text(encoding="utf-8"))
    bf_f2 = json.loads((bf_dir / "f2-compiler.json").read_text(encoding="utf-8"))
    bf_gen = json.loads((bf_dir / "f3-generator.json").read_text(encoding="utf-8"))
    bf_666_bindings = json.loads((bf_dir / "666-bindings.json").read_text(encoding="utf-8"))
    bf_cat_bindings = json.loads((bf_dir / "cat-bindings.json").read_text(encoding="utf-8"))
    bf_666_f2 = json.loads((bf_dir / "666-f2.json").read_text(encoding="utf-8"))
    bf_cat_f2 = json.loads((bf_dir / "cat-f2.json").read_text(encoding="utf-8"))

    # Mixwell (held-out interpreter)
    mw_ev_dir = REPO_ROOT / "tools/futamura/lm_mix/evidence"
    with tarfile.open(mw_ev_dir / "mixwell-artifacts.tar.xz") as tf:
        mw_interp = json.loads(tf.extractfile("mixwell-interpreter.ir.json").read())
        mw_f2 = json.loads(tf.extractfile("mixwell-f2-compiler.ir.json").read())
        mw_target = json.loads(tf.extractfile("mixwell-f2.ir.json").read())
    app_mw_src = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT / "runs/futamura-similix-verified/upstream"),
         "show", f"{SIMILIX_REV}:examples/app.mw"],
        timeout=15,
    )
    app_mw_datum = json.loads(subprocess.check_output(
        ["racket", str(REPO_ROOT / "tools/futamura/cross_ir/read-residual.rkt")],
        input=app_mw_src,
        timeout=30,
    ).decode("utf-8"))
    mw_fixtures = [
        [[], []], [[], [1, 2]], [["a", "b"], []], [[1, 2, 3], [4, 5, 6, 7]],
        [[["x"], []], [[-1, "y"]]], [["a"], ["c", "a", "b"]], [[0, -1], [1]], [[[], ["q"]], []],
    ]
    def _tag_mw(v: Any) -> Any:
        if isinstance(v, list):
            return [_tag_mw(x) for x in v]
        if isinstance(v, str):
            return {"symbol": v}
        return v
    mw_expected = [_tag_mw(a + b) for a, b in mw_fixtures]

    # Pointer OpenAPI (held-out interpreter)
    with tarfile.open(mw_ev_dir / "pointer-artifacts.tar.xz") as tf:
        ptr_interp = json.loads(tf.extractfile("pointer-lifted.ir.json").read())
        ptr_f2 = json.loads(tf.extractfile("f2-compiler.ir.json").read())
    twilio_video_path = REPO_ROOT / "tmp/grand-pointer/67eef840d6932e4cb5f6f43db59cda2bbfcd82bf-twilio_video_v1.json"
    twilio_video_bytes = twilio_video_path.read_bytes()
    twilio_video_doc = json.loads(twilio_video_bytes)

    train_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    dev_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []

    # Helper builders for lm.mix cases
    def jl_comp_case(rule_items: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "target_param": "scope",
            "compilations": [
                {"bindings": it["bindings"], "samples": [{"args": s["args"]} for s in it["samples"]]}
                for it in rule_items
            ],
        }
        expected = [[s["expected"] for s in it["samples"]] for it in rule_items]
        return _cli_case(payload, expected)

    def jed_comp_case(cat_items: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "target_param": "n",
            "compilations": [
                {"bindings": it["bindings"], "samples": [{"args": s["args"]} for s in it["samples"]]}
                for it in cat_items
            ],
        }
        expected = [[s["expected"] for s in it["samples"]] for it in cat_items]
        return _cli_case(payload, expected)

    def prop_comp_case(lineage_name: str, subject_names: list[str]) -> dict[str, Any]:
        subjs = p_report["panel"][lineage_name]["subjects"]
        payload = {
            "target_param": "data",
            "compilations": [
                {
                    "bindings": {"parts": subjs[sn]["parts"]},
                    "samples": [{"args": [c["document"]]} for c in subjs[sn]["cases"]],
                }
                for sn in subject_names
            ],
        }
        expected = [[c["expected"] for c in subjs[sn]["cases"]] for sn in subject_names]
        return _cli_case(payload, expected)

    def bf_comp_cases_for(subject_key: str, bindings: dict[str, Any], indices: list[int]) -> list[dict[str, Any]]:
        subj = bf_obs["subjects"][subject_key]
        out = []
        for idx in indices:
            stdin_txt, tape = subj["inputs"][idx]
            exp = subj["expected"][idx]
            in_files = {"stdin.txt": stdin_txt.encode("utf-8")}
            out_files = {k: base64.b64decode(v) for k, v in exp["files"].items()}
            payload = {
                "target_param": "tape",
                "world_effects": True,
                "compilations": [{"bindings": bindings, "samples": [{"args": [tape]}]}],
            }
            expected = [[{"result": exp["result"], "tape": exp["tape"],
                          "trace": [["read", "stdin.txt"], ["write", "stdout.txt"]]}]]
            out.append(_cli_case(payload, expected, files=in_files, expected_files=out_files))
        return out

    def bf_res_cases_for(subject_key: str, indices: list[int]) -> list[dict[str, Any]]:
        subj = bf_obs["subjects"][subject_key]
        out = []
        for idx in indices:
            stdin_txt, tape = subj["inputs"][idx]
            exp = subj["expected"][idx]
            in_files = {"stdin.txt": stdin_txt.encode("utf-8")}
            out_files = {k: base64.b64decode(v) for k, v in exp["files"].items()}
            payload = {"target_param": "tape", "world_effects": True, "samples": [{"args": [tape]}]}
            expected = [{"result": exp["result"], "tape": exp["tape"],
                         "trace": [["read", "stdin.txt"], ["write", "stdout.txt"]]}]
            out.append(_cli_case(payload, expected, files=in_files, expected_files=out_files))
        return out

    # Provenance shortcuts
    jl_prov = [t_report["jsonlogic"]["native"], t_report["jsonlogic"]["corpus"]]
    jed_prov = [t_report["jed"]]
    expr_pin = p_report["projects"]["expr"]
    dlv_pin = p_report["projects"]["dlv"]
    bf_prov = [
        {"repo": bf_obs["upstream"]["emctague"]["url"], "revision": bf_obs["upstream"]["emctague"]["commit"], "license": "MIT"},
        {"repo": bf_obs["upstream"]["pablojorge"]["url"], "revision": bf_obs["upstream"]["pablojorge"]["commit"], "license": "MIT"},
    ]

    # =========================================================================
    # FAMILY 1 (TRAIN): lm.mix F2 Compiler Generation & F3 Generator Application (8 tasks)
    # =========================================================================
    jl_rules = t_cases["jsonlogic"]
    jed_train_cats = [c for c in t_cases["jed"] if c.get("split") == "train"]
    jed_dev_cats = [c for c in t_cases["jed"] if c.get("split") == "dev"]

    # 1. JSON Logic F2 compiler generation
    train_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/jsonlogic/generate-f2",
        split="train", projection="F2", stage="compiler_generation",
        engine_family="lm-mix-f2-compiler", lineage="jsonlogic",
        oss_repo=jl_prov[0]["repo"], oss_commit=jl_prov[0]["revision"], oss_license=jl_prov[0]["license"],
        provenance=jl_prov, mix_source=pure_mix_src, interpreter_mod=jl_interp, compiler_mod=jl_f2,
        target_param="scope",
        public_cases=[jl_comp_case(jl_rules[:2])],
        private_cases=[jl_comp_case(jl_rules[2:])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Perform the Second Futamura Projection (F2) by specializing the lm.mix specializer "
            "(src://mix.js) to the JSON Logic interpreter (src://interpreter.ir.json). "
            "Self-specialize M with M as the fixed program and {program: I} as the inner static binding "
            "to produce a standalone JSON Logic compiler."
        ),
        mechanistic_trace=(
            "F2 specializes lm.mix to jsonlogic-interpreter.ir.json, freezing the interpreter AST "
            "and declaration map inside mix_0(bindings). The emitted compiler compiles 4 pinned "
            "diegoholiveira JSON Logic rules into standalone scope->value residuals matching jwadhams/json-logic-js."
        ),
        negative_compiler_mod=jed_f2,
    ))

    # 2. JSON Logic F3 generator application
    train_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/jsonlogic/apply-f3-generator",
        split="train", projection="F3", stage="generator_application",
        engine_family="lm-mix-f3-apply-generator", lineage="jsonlogic",
        oss_repo=jl_prov[0]["repo"], oss_commit=jl_prov[0]["revision"], oss_license=jl_prov[0]["license"],
        provenance=jl_prov, mix_source=pure_mix_src, interpreter_mod=jl_interp, compiler_mod=jl_f2,
        target_param="scope",
        public_cases=[jl_comp_case(jl_rules[:2])],
        private_cases=[jl_comp_case(jl_rules[2:])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Apply the Third Futamura Projection compiler generator G = mix(mix, {program: mix}) "
            "derived from src://mix.js to the static binding {program: I} for the JSON Logic "
            "interpreter in src://interpreter.ir.json, emitting the standalone JSON Logic compiler."
        ),
        mechanistic_trace=(
            "Applying the self-applied compiler generator G to {program: jsonlogic-interpreter} "
            "produces a compiler byte-identical to direct F2 generation, verified on all 36 native JSON Logic observations."
        ),
        negative_compiler_mod=jed_f2,
    ))

    # 3. Jed Gettext F2 compiler generation (Django train catalogs only; Git held out!)
    train_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/jed/generate-f2",
        split="train", projection="F2", stage="compiler_generation",
        engine_family="lm-mix-f2-compiler", lineage="jed-django",
        oss_repo=jed_prov[0]["repo"], oss_commit=jed_prov[0]["revision"], oss_license=jed_prov[0]["license"],
        provenance=jed_prov, mix_source=pure_mix_src, interpreter_mod=jed_interp, compiler_mod=jed_f2,
        target_param="n",
        public_cases=[jed_comp_case(jed_train_cats[:2])],
        private_cases=[jed_comp_case(jed_train_cats[2:])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Perform the Second Futamura Projection (F2) by specializing the lm.mix specializer "
            "(src://mix.js) to the Jed gettext plural-expression interpreter (src://interpreter.ir.json). "
            "Emit a standalone compiler that specializes Jed plural AST bindings into standalone count->index residuals."
        ),
        mechanistic_trace=(
            "F2 fixes the Jed plural-forms interpreter inside mix_0(bindings). The compiler is verified "
            "on 5 pinned Django gettext PO catalogs (207 native libintl counts each = 1,035 observations)."
        ),
        negative_compiler_mod=jl_f2,
    ))

    # 4. Jed Gettext F3 generator application (Django train catalogs)
    train_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/jed/apply-f3-generator",
        split="train", projection="F3", stage="generator_application",
        engine_family="lm-mix-f3-apply-generator", lineage="jed-django",
        oss_repo=jed_prov[0]["repo"], oss_commit=jed_prov[0]["revision"], oss_license=jed_prov[0]["license"],
        provenance=jed_prov, mix_source=pure_mix_src, interpreter_mod=jed_interp, compiler_mod=jed_f2,
        target_param="n",
        public_cases=[jed_comp_case(jed_train_cats[:2])],
        private_cases=[jed_comp_case(jed_train_cats[2:])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Apply the Third Futamura Projection compiler generator G = mix(mix, {program: mix}) "
            "derived from src://mix.js to {program: I} for the Jed plural interpreter in "
            "src://interpreter.ir.json, emitting the standalone Jed plural compiler."
        ),
        mechanistic_trace=(
            "Applying F3 compiler generator G to the Jed interpreter emits the exact compiler entry "
            "verified against 1,035 libintl dngettext observations across Django PO catalogs."
        ),
        negative_compiler_mod=jl_f2,
    ))

    # 5. property-expr F2 compiler generation (dlv held out for dev!)
    train_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/property-expr/generate-f2",
        split="train", projection="F2", stage="compiler_generation",
        engine_family="lm-mix-f2-compiler", lineage="property-expr",
        oss_repo=expr_pin["repo"], oss_commit=expr_pin["revision"], oss_license=expr_pin["license"],
        provenance=[expr_pin], mix_source=pure_mix_src, interpreter_mod=expr_interp, compiler_mod=expr_f2,
        target_param="data",
        public_cases=[prop_comp_case("expr", ["scriptsTest", "scriptsBuild"])],
        private_cases=[prop_comp_case("expr", ["filesSecond", "nodeEngine"])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Perform the Second Futamura Projection (F2) by specializing the lm.mix specializer "
            "(src://mix.js) to the property-expr safe getter interpreter (src://interpreter.ir.json). "
            "Emit a standalone compiler accepting {parts: [...]} bindings and returning standalone data->value getters."
        ),
        mechanistic_trace=(
            "F2 specializes lm.mix to the pinned jquense/expr safe getter interpreter. The compiler compiles "
            "four selectors across unmodified property-expr, semver, yup, and acorn package.json manifests."
        ),
        negative_compiler_mod=jed_f2,
    ))

    # 6. property-expr F3 generator application
    train_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/property-expr/apply-f3-generator",
        split="train", projection="F3", stage="generator_application",
        engine_family="lm-mix-f3-apply-generator", lineage="property-expr",
        oss_repo=expr_pin["repo"], oss_commit=expr_pin["revision"], oss_license=expr_pin["license"],
        provenance=[expr_pin], mix_source=pure_mix_src, interpreter_mod=expr_interp, compiler_mod=expr_f2,
        target_param="data",
        public_cases=[prop_comp_case("expr", ["scriptsTest", "scriptsBuild"])],
        private_cases=[prop_comp_case("expr", ["filesSecond", "nodeEngine"])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Apply the Third Futamura Projection compiler generator G = mix(mix, {program: mix}) "
            "derived from src://mix.js to {program: I} for the property-expr getter interpreter in "
            "src://interpreter.ir.json, emitting the standalone property-path compiler."
        ),
        mechanistic_trace=(
            "Applying G to jquense/expr produces the exact F3->F2 compiler verified on all 16 native "
            "selector x manifest observations."
        ),
        negative_compiler_mod=jed_f2,
    ))

    # 7. Brainfuck Effectful F2 compiler generation (real filesystem & mutable tape!)
    train_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/brainfuck-effect/generate-f2",
        split="train", projection="F2", stage="compiler_generation",
        engine_family="lm-mix-bf-effect-f2", lineage="brainfuck-effect",
        oss_repo=bf_prov[0]["repo"], oss_commit=bf_prov[0]["revision"], oss_license=bf_prov[0]["license"],
        provenance=bf_prov, mix_source=eff_mix_src, interpreter_mod=bf_interp, compiler_mod=bf_f2,
        target_param="tape",
        public_cases=bf_comp_cases_for("666", bf_666_bindings, [0, 1]),
        private_cases=bf_comp_cases_for("666", bf_666_bindings, [4, 5]) + bf_comp_cases_for("cat", bf_cat_bindings, [0, 4, 5]),
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Perform the Second Futamura Projection (F2) by specializing the effect-preserving lm.mix "
            "specializer (src://mix.js) to the Brainfuck interpreter (src://interpreter.ir.json) which "
            "performs deferred filesystem effects (effects.read('stdin.txt'), effects.write('stdout.txt', out)) "
            "and mutates a caller-owned tape. Emit a standalone Brainfuck compiler that forbids I/O during "
            "compilation and emits standalone tape-mutating, filesystem-writing residuals."
        ),
        mechanistic_trace=(
            "F2 specializes the effect-aware mixer to emctague's Brainfuck interpreter, freezing static source "
            "and bracket maps while keeping tape and stdin dynamic. Verified on 666.bf and cat.bf with real "
            "/world stdin.txt -> stdout.txt world_sha256 and mutated tape observations."
        ),
        negative_compiler_mod=jed_f2,
    ))

    # 8. Brainfuck Effectful F3 generator application
    train_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/brainfuck-effect/apply-f3-generator",
        split="train", projection="F3", stage="generator_application",
        engine_family="lm-mix-bf-effect-f3", lineage="brainfuck-effect",
        oss_repo=bf_prov[0]["repo"], oss_commit=bf_prov[0]["revision"], oss_license=bf_prov[0]["license"],
        provenance=bf_prov, mix_source=eff_mix_src, interpreter_mod=bf_interp, compiler_mod=bf_f2,
        target_param="tape",
        public_cases=bf_comp_cases_for("666", bf_666_bindings, [0, 1]),
        private_cases=bf_comp_cases_for("666", bf_666_bindings, [4, 5]) + bf_comp_cases_for("cat", bf_cat_bindings, [0, 4, 5]),
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Apply the effect-preserving Third Futamura Projection compiler generator G = mix(mix, {program: mix}) "
            "derived from src://mix.js to {program: I} for the Brainfuck interpreter in src://interpreter.ir.json, "
            "emitting the standalone Brainfuck compiler with deferred filesystem and tape effects."
        ),
        mechanistic_trace=(
            "Applying the effectful F3 generator to emctague's Brainfuck interpreter yields the exact F2 compiler, "
            "verified on 666.bf and cat.bf with real Bubblewrap filesystem world_sha256 checks."
        ),
        negative_compiler_mod=jed_f2,
    ))

    # =========================================================================
    # FAMILY 2 (TRAIN): lm.mix F2 Compiler Applications (6 tasks)
    # =========================================================================
    for idx, rule_name in ((0, "rule-200"), (1, "rule-215")):
        item = jl_rules[idx]
        obs = t_report["cases"]["jsonlogic"][item["key"]]
        res_mod = load_t(obs["filename"])
        wrong_mod = load_t(obs["wrong_specialization"]["filename"])
        pub_s = item["samples"][:3]
        priv_s = item["samples"][3:]
        train_items.append(_build_lm_residual_task(
            task_id=f"futamura-f23/lm-mix/jsonlogic/apply-f2-{rule_name}",
            split="train", engine_family="lm-mix-f2-apply-target",
            lineage=f"jsonlogic/{rule_name}",
            oss_repo=jl_prov[0]["repo"], oss_commit=jl_prov[0]["revision"], oss_license=jl_prov[0]["license"],
            provenance=jl_prov, compiler_mod=jl_f2, guest_desc=item["guest"], bindings_obj=item["bindings"],
            residual_mod=res_mod, wrong_residual_mod=wrong_mod, target_param="scope",
            public_cases=[_cli_case({"target_param": "scope", "samples": [{"args": s["args"]} for s in pub_s]},
                                    [s["expected"] for s in pub_s])],
            private_cases=[_cli_case({"target_param": "scope", "samples": [{"args": s["args"]} for s in priv_s]},
                                     [s["expected"] for s in priv_s])],
            eval_mjs=eval_mjs,
            prompt_intro=(
                f"Apply the frozen F2 JSON Logic compiler (src://compiler_entry.ir.json) to the pinned "
                f"diegoholiveira JSON Logic rule {rule_name} (src://guest.json, src://bindings.json) "
                "and emit the standalone residual module."
            ),
            mechanistic_trace=f"F2 compiler application specializes JSON Logic {rule_name} to a standalone scope->value residual verified on 9 real contexts.",
        ))

    for idx, short_name in ((0, "django-cs"), (4, "django-ro")):
        item = jed_train_cats[idx]
        obs = t_report["cases"]["jed"][item["key"]]
        res_mod = load_t(obs["filename"])
        wrong_mod = load_t(obs["wrong_specialization"]["filename"])
        pub_s = item["samples"][:12]
        priv_s = item["samples"][12:]
        train_items.append(_build_lm_residual_task(
            task_id=f"futamura-f23/lm-mix/jed/apply-f2-{short_name}",
            split="train", engine_family="lm-mix-f2-apply-target",
            lineage=f"jed/{short_name}",
            oss_repo=item["provenance"]["repo"], oss_commit=item["provenance"]["revision"],
            oss_license=item["provenance"]["license"],
            provenance=jed_prov + [item["provenance"]],
            compiler_mod=jed_f2, guest_desc=item["guest"], bindings_obj=item["bindings"],
            residual_mod=res_mod, wrong_residual_mod=wrong_mod, target_param="n",
            public_cases=[_cli_case({"target_param": "n", "samples": [{"args": s["args"]} for s in pub_s]},
                                    [s["expected"] for s in pub_s])],
            private_cases=[_cli_case({"target_param": "n", "samples": [{"args": s["args"]} for s in priv_s]},
                                     [s["expected"] for s in priv_s])],
            eval_mjs=eval_mjs,
            prompt_intro=(
                f"Apply the frozen F2 Jed plural compiler (src://compiler_entry.ir.json) to the pinned "
                f"Django PO catalog {item['key']} (src://guest.json, src://bindings.json) and emit "
                "the standalone count->plural-index residual."
            ),
            mechanistic_trace=f"F2 compiler application emits the standalone plural index residual for {item['key']}, matching all 207 libintl observations.",
        ))

    # Brainfuck F2 applications (666.bf and cat.bf with real filesystem worlds!)
    train_items.append(_build_lm_residual_task(
        task_id="futamura-f23/lm-mix/brainfuck-effect/apply-f2-666",
        split="train", engine_family="lm-mix-bf-effect-apply",
        lineage="brainfuck/666",
        oss_repo=bf_prov[1]["repo"], oss_commit=bf_prov[1]["revision"], oss_license=bf_prov[1]["license"],
        provenance=bf_prov, compiler_mod=bf_f2,
        guest_desc={"repo": "pablojorge/brainfuck", "file": "programs/666.bf"},
        bindings_obj=bf_666_bindings, residual_mod=bf_666_f2, wrong_residual_mod=bf_cat_f2,
        target_param="tape",
        public_cases=bf_res_cases_for("666", [0, 1]),
        private_cases=bf_res_cases_for("666", [2, 3, 4, 5]),
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Apply the frozen effectful F2 Brainfuck compiler (src://compiler_entry.ir.json) to "
            "pablojorge's programs/666.bf (src://bindings.json). Emit the standalone residual accepting "
            "a dynamic mutable tape and performing deferred effects.read('stdin.txt') and "
            "effects.write('stdout.txt', output)."
        ),
        mechanistic_trace="F2 compiler application on 666.bf produces a standalone effectful residual verified across 6 real Bubblewrap filesystem and tape worlds.",
    ))

    train_items.append(_build_lm_residual_task(
        task_id="futamura-f23/lm-mix/brainfuck-effect/apply-f2-cat",
        split="train", engine_family="lm-mix-bf-effect-apply",
        lineage="brainfuck/cat",
        oss_repo=bf_prov[0]["repo"], oss_commit=bf_prov[0]["revision"], oss_license=bf_prov[0]["license"],
        provenance=bf_prov, compiler_mod=bf_f2,
        guest_desc={"repo": "emctague/brainfuck-code", "file": "cat.bf"},
        bindings_obj=bf_cat_bindings, residual_mod=bf_cat_f2, wrong_residual_mod=bf_666_f2,
        target_param="tape",
        public_cases=bf_res_cases_for("cat", [0, 1]),
        private_cases=bf_res_cases_for("cat", [2, 3, 4, 5]),
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Apply the frozen effectful F2 Brainfuck compiler (src://compiler_entry.ir.json) to "
            "emctague's cat.bf (src://bindings.json). Emit the standalone residual accepting a dynamic "
            "mutable tape and echoing stdin.txt to stdout.txt via effects.read and effects.write."
        ),
        mechanistic_trace="F2 compiler application on cat.bf produces a standalone effectful residual verified across 6 real Bubblewrap filesystem and tape worlds.",
    ))

    # =========================================================================
    # FAMILY 3 (TRAIN): lm.mix F3 Compiler-Generator Self-Application (4 tasks)
    # =========================================================================
    pure_gen_entry = {"format": pure_gen["format"], "entry": pure_gen["entry"], "body": [pure_gen["body"][0]]}
    pure_f3_layout, pure_f3_windows = plan_slots(pure_gen_entry, byte_limit=4200)
    assert assemble_slots(pure_f3_layout, pure_f3_windows) == pure_gen_entry

    bf_gen_entry = {"format": bf_gen["format"], "entry": bf_gen["entry"], "body": [bf_gen["body"][0]]}
    bf_f3_layout, bf_f3_windows = plan_slots(bf_gen_entry, byte_limit=4200)
    assert assemble_slots(bf_f3_layout, bf_f3_windows) == bf_gen_entry

    # Helper for pure F3 3-stage verification case
    def pure_f3_case_train_public() -> dict[str, Any]:
        payload = {
            "chains": [
                {
                    "interpreter": jl_interp,
                    "target_param": "scope",
                    "compilations": [
                        {"bindings": jl_rules[0]["bindings"], "samples": [{"args": s["args"]} for s in jl_rules[0]["samples"][:4]]},
                    ],
                },
            ],
        }
        expected = [[[s["expected"] for s in jl_rules[0]["samples"][:4]]]]
        return _cli_case(payload, expected)

    def pure_f3_case_train_private() -> dict[str, Any]:
        expr_subjs = p_report["panel"]["expr"]["subjects"]
        payload = {
            "chains": [
                {
                    "interpreter": jed_interp,
                    "target_param": "n",
                    "compilations": [
                        {"bindings": jed_train_cats[0]["bindings"], "samples": [{"args": s["args"]} for s in jed_train_cats[0]["samples"][:25]]},
                    ],
                },
                {
                    "interpreter": expr_interp,
                    "target_param": "data",
                    "compilations": [
                        {"bindings": {"parts": expr_subjs["filesSecond"]["parts"]},
                         "samples": [{"args": [c["document"]]} for c in expr_subjs["filesSecond"]["cases"]]},
                    ],
                },
            ],
        }
        expected = [
            [[s["expected"] for s in jed_train_cats[0]["samples"][:25]]],
            [[c["expected"] for c in expr_subjs["filesSecond"]["cases"]]],
        ]
        return _cli_case(payload, expected)

    for w_idx in (0, 1, 2):
        train_items.append(_build_lm_f3_window_task(
            task_id=f"futamura-f23/lm-mix/cogen-self/f3-window-{w_idx:02d}",
            split="train", engine_family="lm-mix-f3-self-window",
            lineage=f"lm-mix-cogen/window-{w_idx:02d}",
            oss_repo=jl_prov[0]["repo"], oss_commit=jl_prov[0]["revision"], oss_license=jl_prov[0]["license"],
            provenance=jed_prov + jl_prov,
            mix_source=pure_mix_src, generator_mod=pure_gen,
            layout=pure_f3_layout, all_windows=pure_f3_windows, window_index=w_idx,
            public_cases=[pure_f3_case_train_public()],
            private_cases=[pure_f3_case_train_private()],
            eval_mjs=eval_mjs,
            prompt_intro=(
                f"Perform the Third Futamura Projection (F3) by self-applying lm.mix (src://mix.js) "
                f"to itself (fixed program M, inner binding {{program: M}}) to construct window {w_idx:02d} "
                "of the compiler generator G's entry procedure mix_0(bindings)."
            ),
            mechanistic_trace=(
                f"F3 self-application window {w_idx:02d} supplies {len(pure_f3_windows[w_idx])} exact positional "
                "AST fragments of G. Assembled G generates compilers for JSON Logic, Jed, and property-expr "
                "whose compiled targets pass all native oracle checks."
            ),
        ))

    # Effectful Brainfuck F3 self-application window 0
    def bf_f3_case(subject_key: str, bindings: dict[str, Any], idx: int) -> dict[str, Any]:
        subj = bf_obs["subjects"][subject_key]
        stdin_txt, tape = subj["inputs"][idx]
        exp = subj["expected"][idx]
        in_files = {"stdin.txt": stdin_txt.encode("utf-8")}
        out_files = {k: base64.b64decode(v) for k, v in exp["files"].items()}
        payload = {
            "chains": [
                {
                    "interpreter": bf_interp,
                    "target_param": "tape",
                    "world_effects": True,
                    "compilations": [{"bindings": bindings, "samples": [{"args": [tape]}]}],
                },
            ],
        }
        expected = [[[{"result": exp["result"], "tape": exp["tape"],
                       "trace": [["read", "stdin.txt"], ["write", "stdout.txt"]]}]]]
        return _cli_case(payload, expected, files=in_files, expected_files=out_files)

    train_items.append(_build_lm_f3_window_task(
        task_id="futamura-f23/lm-mix/bf-cogen-self/f3-window-00",
        split="train", engine_family="lm-mix-bf-effect-f3-self",
        lineage="lm-mix-bf-cogen/window-00",
        oss_repo=bf_prov[0]["repo"], oss_commit=bf_prov[0]["revision"], oss_license=bf_prov[0]["license"],
        provenance=bf_prov,
        mix_source=eff_mix_src, generator_mod=bf_gen,
        layout=bf_f3_layout, all_windows=bf_f3_windows, window_index=0,
        public_cases=[bf_f3_case("666", bf_666_bindings, 0)],
        private_cases=[bf_f3_case("cat", bf_cat_bindings, 0), bf_f3_case("cat", bf_cat_bindings, 5)],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Perform the Third Futamura Projection (F3) by self-applying the effect-preserving lm.mix "
            "(src://mix.js) to itself to construct window 00 of the effectful compiler generator G_eff. "
            "When assembled, G_eff({program: bf_interpreter}) must emit a Brainfuck compiler whose "
            "compiled residuals perform deferred stdin.txt -> stdout.txt I/O and tape mutations."
        ),
        mechanistic_trace=(
            "Effectful F3 self-application window 00 constructs G_eff's entry fragment. Assembled G_eff "
            "generates the Brainfuck compiler, compiles 666.bf and cat.bf, and passes native world_sha256 checks."
        ),
    ))

    # =========================================================================
    # FAMILY 4 (TRAIN + DEV): Flowchart Native Haskell AST F2 & F3 (3 train + 1 dev)
    # =========================================================================
    fc_dir = REPO_ROOT / "runs/inkling-v17-stage5-flowchart-f3"
    fc_rows = [json.loads(l) for l in (fc_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fc_layout = json.loads((fc_dir / "layout.json").read_text(encoding="utf-8"))
    fc_f2_raw = gzip.decompress((fc_dir / "f2.prog.gz").read_bytes()).decode("utf-8")
    fc_f3_raw = gzip.decompress((fc_dir / "f3.prog.gz").read_bytes()).decode("utf-8")
    fc_f1_raw = gzip.decompress((fc_dir / "f1.prog.gz").read_bytes()).decode("utf-8")
    fc_license = (fc_dir / "LICENSE").read_text(encoding="utf-8")

    # Parse exact upstream Haskell sources embedded in fc_rows[0]
    fc_sources: dict[str, str] = {}
    for sec in fc_rows[0]["messages"][0]["content"].split("--- ")[1:]:
        hdr, body = sec.split(" ---\n", 1)
        fc_sources[hdr] = body.rstrip() + "\n"

    # Extract embedded turingInterpreter & mix ProgVal from f2/f3 using our pure-Python Flowchart parser
    ns: dict[str, Any] = {}
    exec(FLOWCHART_EVAL_PY, ns)
    f2_parsed = ns["parse_value"](fc_f2_raw)
    f3_parsed = ns["parse_value"](fc_f3_raw)

    def _find_first_prog(obj: Any):
        if isinstance(obj, ns["ProgVal"]):
            return obj.prog
        for attr in ("blocks", "assigns", "items"):
            if hasattr(obj, attr):
                for child in getattr(obj, attr):
                    hit = _find_first_prog(child)
                    if hit is not None:
                        return hit
        for attr in ("expr", "jump", "cond", "val", "a", "b", "c"):
            if hasattr(obj, attr):
                hit = _find_first_prog(getattr(obj, attr))
                if hit is not None:
                    return hit
        return None

    tm_prog = _find_first_prog(f2_parsed.prog)
    mix_prog = _find_first_prog(f3_parsed.prog)
    tm_div = ns["program_static_vars"](tm_prog, ["q"])
    mix_div = ns["program_static_vars"](mix_prog, ["program", "staticVars"])
    replace_first_one = ns["ListVal"]((
        ns["ListVal"]((ns["StringLiteral"]("if"), ns["IntLiteral"](0), ns["IntLiteral"](3))),
        ns["ListVal"]((ns["StringLiteral"]("right"),)),
        ns["ListVal"]((ns["StringLiteral"]("goto"), ns["IntLiteral"](0))),
        ns["ListVal"]((ns["StringLiteral"]("write"), ns["IntLiteral"](1))),
    ))
    guest_bindings_hs = ns["hs_show"](ns["ListVal"]((ns["ListVal"]((ns["StringLiteral"]("q"), replace_first_one)),)))
    compiler_bindings_hs = ns["hs_show"](ns["ListVal"]((
        ns["ListVal"]((ns["StringLiteral"]("program"), ns["ProgVal"](tm_prog))),
        ns["ListVal"]((ns["StringLiteral"]("staticVars"), tm_div)),
    )))
    generator_bindings_hs = ns["hs_show"](ns["ListVal"]((
        ns["ListVal"]((ns["StringLiteral"]("program"), ns["ProgVal"](mix_prog))),
        ns["ListVal"]((ns["StringLiteral"]("staticVars"), mix_div)),
    )))
    fc_tapes = [[1, 1, 0, 1, 0, 1], [0, 1], [1, 0], [1, 1, 1, 0, 0], [0]]
    fc_expected = [[1, *t[t.index(0) + 1:]] for t in fc_tapes]
    fc_prov = [{"repo": FLOWCHART_REPO, "revision": FLOWCHART_REV, "license": "BSD-3-Clause"}]

    # 19. Flowchart F2 Turing compiler (COMPLETE 12.6KB f2.prog in ONE edit!)
    fc_f2_ws = {k: v for k, v in fc_sources.items() if k != "test/Turing/TestPrograms.hs"}
    fc_f2_ws["LICENSE"] = fc_license
    fc_f2_row = {
        "id": "futamura-f23/flowchart/turing/generate-f2",
        "task_id": "futamura-f23/flowchart/turing/generate-f2",
        "split": "train",
        "operator": "F2",
        "projection": "F2",
        "stage": "compiler_generation",
        "engine_family": "flowchart-f2-compiler",
        "track": "futamura_f23_interactive",
        "language": "python",
        "source_language": "haskell",
        "source_files": sorted(fc_f2_ws),
        "source_entry": "src/Flowchart/Mix.hs",
        "lineage": "flowchart/turing-f2",
        "oss_repo": FLOWCHART_REPO,
        "oss_commit": FLOWCHART_REV,
        "oss_license": "BSD-3-Clause",
        "provenance": fc_prov,
        "prompt": (
            "Perform the Second Futamura Projection (F2) on the Haskell Flowchart specializer in src://src/Flowchart/Mix.hs. "
            'Self-apply mix using programStaticVars mix ["program","staticVars"], fixing inner program to turingInterpreter '
            '(src://src/Turing/Interpreter.hs) and inner staticVars to programStaticVars turingInterpreter ["q"], leaving vs0 dynamic. '
            "Write the COMPLETE compiler as the canonical Haskell Show Value `Prog (Program ...)` to dst://compiler.prog. "
            "dst://driver.py executes your compiler on replaceFirstOne and verifies the emitted target across dynamic tapes."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": fc_f2_ws,
            "target_contract": _flowchart_py_contract(),
            "target_starter_files": {
                "driver.py": FLOWCHART_F2_DRIVER_PY,
                "flowchart_eval.py": FLOWCHART_EVAL_PY,
            },
            "target_edit_files": ["compiler.prog"],
            "public_cases": [_cli_case({"guest_bindings": guest_bindings_hs, "tapes": fc_tapes[:1]}, fc_expected[:1])],
            "private_cases": [_cli_case({"guest_bindings": guest_bindings_hs, "tapes": fc_tapes[1:]}, fc_expected[1:])],
        },
    }
    fc_f2_ref = {
        "edit_file": "compiler.prog",
        "content": fc_f2_raw,
        "mechanistic_trace": (
            "Flowchart F2 self-application freezes turingInterpreter and its static division in compiler.prog. "
            "Running compiler.prog on replaceFirstOne emits the exact F1 target matching all 5 native GHC tapes."
        ),
        "submit_text": "Submit the verified complete Flowchart F2 Turing compiler.",
    }
    # Negative control: supply F1 target (wrong stage!) as F2 compiler
    fc_f2_neg = {"edit_file": "compiler.prog", "content": fc_f1_raw}
    train_items.append((fc_f2_row, fc_f2_ref, fc_f2_neg))

    # 20, 21, 22 (train) + Dev #7: Flowchart F3 Compiler-Generator 4 balanced windows (<= 11.5KB each!)
    all_fc_f3_blocks = [
        line for r in fc_rows if r["projection"] == "F3"
        for line in r["messages"][-1]["content"].splitlines()
    ]
    fc_f3_windows_lines: list[list[str]] = []
    cur_blk: list[str] = []
    cur_bytes = 0
    for blk in all_fc_f3_blocks:
        if cur_blk and cur_bytes + len(blk) > 11500:
            fc_f3_windows_lines.append(cur_blk)
            cur_blk, cur_bytes = [], 0
        cur_blk.append(blk)
        cur_bytes += len(blk)
    if cur_blk:
        fc_f3_windows_lines.append(cur_blk)
    assert len(fc_f3_windows_lines) == 4
    import re as _re
    fc_bal_layout = {
        "variables": fc_layout["variables"],
        "windows": [
            [_re.match(r'^BasicBlock \(Label "([^"]+)"\) ', b).group(1) for b in w]
            for w in fc_f3_windows_lines
        ],
    }
    all_fc_labels = [lbl for win in fc_bal_layout["windows"] for lbl in win]
    fc_mix_ws = {k: v for k, v in fc_sources.items() if k.startswith("src/Flowchart/")}
    fc_mix_ws["LICENSE"] = fc_license

    for w_idx in range(4):
        labels = fc_bal_layout["windows"][w_idx]
        first = all_fc_labels.index(labels[0])
        last = first + len(labels) - 1
        split = "train" if w_idx < 3 else "dev"
        ws = {
            **fc_mix_ws,
            "layout.json": json.dumps({
                "variables": fc_bal_layout["variables"],
                "all_labels": all_fc_labels,
                "target_window": w_idx,
                "target_range": [first, last],
                "target_labels": labels,
            }, indent=2) + "\n",
        }
        starter = {
            "driver.py": FLOWCHART_F3_WINDOW_DRIVER_PY,
            "flowchart_eval.py": FLOWCHART_EVAL_PY,
            "f3_bundle.json": wire({
                "layout": fc_bal_layout,
                "target_window": w_idx,
                "all_windows": [None if i == w_idx else fc_f3_windows_lines[i] for i in range(4)],
                "compiler_bindings": compiler_bindings_hs,
                "generator_bindings": generator_bindings_hs,
                "guest_bindings": guest_bindings_hs,
            }) + "\n",
        }
        row = {
            "id": f"futamura-f23/flowchart/cogen/f3-window-{w_idx:02d}",
            "task_id": f"futamura-f23/flowchart/cogen/f3-window-{w_idx:02d}",
            "split": split,
            "operator": "F3",
            "projection": "F3",
            "stage": "generator_self_application",
            "engine_family": "flowchart-f3-self-window",
            "track": "futamura_f23_interactive",
            "language": "python",
            "source_language": "haskell",
            "source_files": sorted(ws),
            "source_entry": "layout.json",
            "lineage": f"flowchart/f3-window-{w_idx:02d}",
            "oss_repo": FLOWCHART_REPO,
            "oss_commit": FLOWCHART_REV,
            "oss_license": "BSD-3-Clause",
            "provenance": fc_prov,
            "prompt": (
                "Perform the Third Futamura Projection (F3) on the Haskell Flowchart specializer (src://src/Flowchart/Mix.hs). "
                'Evaluate mix on program=mix, staticVars=programStaticVars mix ["program","staticVars"], and vs0 bound to '
                "mix and its own division. Read src://layout.json for the exact block range and labels to emit. "
                f"Write ONLY blocks {first}..{last} ({', '.join(labels)}) as canonical Haskell Show BasicBlock lines "
                "(one per line, no surrounding Prog/Program wrapper or commas) to dst://window.blocks. "
                "dst://driver.py assembles the complete F3 compiler generator, verifies F3 -> F2 -> F1 -> Turing tapes, "
                "and on private verification also tests F3 self-reproduction (f3(mix) == f3)."
            ),
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_files": ws,
                "target_contract": _flowchart_py_contract(),
                "target_starter_files": starter,
                "target_edit_files": ["window.blocks"],
                "public_cases": [_cli_case({"tapes": fc_tapes[:1], "self_apply": False}, fc_expected[:1])],
                "private_cases": [_cli_case({"tapes": fc_tapes[1:], "self_apply": True}, fc_expected[1:])],
            },
        }
        ref = {
            "edit_file": "window.blocks",
            "content": "\n".join(fc_f3_windows_lines[w_idx]) + "\n",
            "mechanistic_trace": (
                f"Flowchart F3 window {w_idx:02d} emits {len(labels)} canonical BasicBlocks of the compiler generator. "
                "Assembled f3.prog reproduces itself under F3(mix) and generates the exact Turing compiler f2.prog."
            ),
            "submit_text": f"Submit verified Flowchart F3 compiler-generator window {w_idx:02d}.",
        }
        # Negative control: valid BasicBlock labels but returning Unit immediately
        neg_lines = [f'BasicBlock (Label "{lbl}") [] (Return (Constant Unit))' for lbl in labels]
        neg = {"edit_file": "window.blocks", "content": "\n".join(neg_lines) + "\n"}
        if split == "train":
            train_items.append((row, ref, neg))
        else:
            dev_items.append((row, ref, neg))

    # =========================================================================
    # HELD-OUT DEV TASKS (6 more -> 7 total, strictly disjoint interpreters/workloads!)
    # =========================================================================

    # Dev #1: WHOLLY HELD-OUT INTERPRETER `developit/dlv` F2 compiler generation
    dev_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/property-dlv/generate-f2",
        split="dev", projection="F2", stage="compiler_generation",
        engine_family="lm-mix-f2-compiler", lineage="property-dlv",
        oss_repo=dlv_pin["repo"], oss_commit=dlv_pin["revision"], oss_license=dlv_pin["license"],
        provenance=[dlv_pin], mix_source=pure_mix_src, interpreter_mod=dlv_interp, compiler_mod=dlv_f2,
        target_param="data",
        public_cases=[prop_comp_case("dlv", ["scriptsTest", "scriptsBuild"])],
        private_cases=[prop_comp_case("dlv", ["filesSecond", "nodeEngine"])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Perform the Second Futamura Projection (F2) by specializing the lm.mix specializer "
            "(src://mix.js) to the held-out developit/dlv getter interpreter (src://interpreter.ir.json). "
            "Emit a standalone compiler accepting {parts: [...]} bindings and returning standalone data->value getters."
        ),
        mechanistic_trace="Held-out F2 compiler generation for developit/dlv verified on 4 selectors x 4 real OSS manifests.",
        negative_compiler_mod=jed_f2,
    ))

    # Dev #2: WHOLLY HELD-OUT INTERPRETER `developit/dlv` F3 generator application
    dev_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/property-dlv/apply-f3-generator",
        split="dev", projection="F3", stage="generator_application",
        engine_family="lm-mix-f3-apply-generator", lineage="property-dlv",
        oss_repo=dlv_pin["repo"], oss_commit=dlv_pin["revision"], oss_license=dlv_pin["license"],
        provenance=[dlv_pin], mix_source=pure_mix_src, interpreter_mod=dlv_interp, compiler_mod=dlv_f2,
        target_param="data",
        public_cases=[prop_comp_case("dlv", ["scriptsTest", "scriptsBuild"])],
        private_cases=[prop_comp_case("dlv", ["filesSecond", "nodeEngine"])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Apply the Third Futamura Projection compiler generator G = mix(mix, {program: mix}) "
            "derived from src://mix.js to {program: I} for the held-out developit/dlv interpreter in "
            "src://interpreter.ir.json, emitting the standalone dlv compiler."
        ),
        mechanistic_trace="Held-out F3 generator application for developit/dlv verified on 16 native manifest observations.",
        negative_compiler_mod=jed_f2,
    ))

    # Dev #3: WHOLLY HELD-OUT INTERPRETER Anders Bondorf's `Similix/Mixwell` F2 compiler generation
    mw_pub_payload = {
        "target_param": "vals",
        "compilations": [{"bindings": {"program": app_mw_datum}, "samples": [{"args": [_tag_mw(f)]} for f in mw_fixtures[:4]]}],
    }
    mw_priv_payload = {
        "target_param": "vals",
        "compilations": [{"bindings": {"program": app_mw_datum}, "samples": [{"args": [_tag_mw(f)]} for f in mw_fixtures[4:]]}],
    }
    mw_prov = [{"repo": "https://github.com/shih-liang/Similix", "revision": SIMILIX_REV, "license": "GPL-2.0-or-later"}]
    dev_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/mixwell/generate-f2",
        split="dev", projection="F2", stage="compiler_generation",
        engine_family="lm-mix-f2-compiler", lineage="similix-mixwell",
        oss_repo=mw_prov[0]["repo"], oss_commit=SIMILIX_REV, oss_license=mw_prov[0]["license"],
        provenance=mw_prov, mix_source=pure_mix_src, interpreter_mod=mw_interp, compiler_mod=mw_f2,
        target_param="vals",
        public_cases=[_cli_case(mw_pub_payload, [mw_expected[:4]])],
        private_cases=[_cli_case(mw_priv_payload, [mw_expected[4:]])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Perform the Second Futamura Projection (F2) by specializing the lm.mix specializer "
            "(src://mix.js) to Anders Bondorf's held-out Mixwell interpreter (src://interpreter.ir.json). "
            "Emit a standalone Mixwell compiler that compiles Mixwell programs (such as Similix examples/app.mw) "
            "into standalone list-processing residuals."
        ),
        mechanistic_trace="Held-out F2 compiler generation for Similix Mixwell verified against 8 native Racket observations on examples/app.mw.",
        negative_compiler_mod=jed_f2,
    ))

    # Dev #4: WHOLLY HELD-OUT INTERPRETER JSON Pointer OpenAPI F2 compiler generation
    # Uses unmodified real Twilio OpenAPI twilio_video_v1.json (303 KB) with real $ref lookups!
    ptr_ref_1 = "#/components/schemas/composition_enum_format"
    ptr_ref_2 = "#/components/schemas/composition_enum_status"
    ptr_ref_3 = "#/components/schemas/recording_enum_status"
    ptr_ref_miss = "#/components/schemas/recording_enum_source"

    def _resolve_ptr(doc: dict[str, Any], ref: str) -> dict[str, Any]:
        cur: Any = doc
        for tok in ref[2:].split("/"):
            if isinstance(cur, dict) and tok in cur:
                cur = cur[tok]
            else:
                return {}
        return {"value": cur}

    ptr_prov = [{"repo": "https://github.com/twilio/twilio-oai", "revision": "67eef840d6932e4cb5f6f43db59cda2bbfcd82bf", "license": "Apache-2.0"}]
    ptr_pub_case = _cli_case(
        {
            "target_param": "document",
            "compilations": [
                {"bindings": {"reference": ptr_ref_1}, "samples": [{"world_json_file": "twilio_video_v1.json"}]},
                {"bindings": {"reference": ptr_ref_miss}, "samples": [{"world_json_file": "twilio_video_v1.json"}]},
            ],
        },
        [[_resolve_ptr(twilio_video_doc, ptr_ref_1)], [_resolve_ptr(twilio_video_doc, ptr_ref_miss)]],
        files={"twilio_video_v1.json": twilio_video_bytes},
    )
    ptr_priv_case = _cli_case(
        {
            "target_param": "document",
            "compilations": [
                {"bindings": {"reference": ptr_ref_2}, "samples": [{"world_json_file": "twilio_video_v1.json"}]},
                {"bindings": {"reference": ptr_ref_3}, "samples": [{"world_json_file": "twilio_video_v1.json"}]},
            ],
        },
        [[_resolve_ptr(twilio_video_doc, ptr_ref_2)], [_resolve_ptr(twilio_video_doc, ptr_ref_3)]],
        files={"twilio_video_v1.json": twilio_video_bytes},
    )
    dev_items.append(_build_lm_compiler_task(
        task_id="futamura-f23/lm-mix/pointer-openapi/generate-f2",
        split="dev", projection="F2", stage="compiler_generation",
        engine_family="lm-mix-f2-compiler", lineage="pointer-openapi",
        oss_repo=ptr_prov[0]["repo"], oss_commit=ptr_prov[0]["revision"], oss_license=ptr_prov[0]["license"],
        provenance=ptr_prov, mix_source=pure_mix_src, interpreter_mod=ptr_interp, compiler_mod=ptr_f2,
        target_param="document",
        public_cases=[ptr_pub_case],
        private_cases=[ptr_priv_case],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Perform the Second Futamura Projection (F2) by specializing the lm.mix specializer "
            "(src://mix.js) to the held-out RFC 6901 JSON Pointer OpenAPI resolver interpreter "
            "(src://interpreter.ir.json). Emit a standalone compiler accepting {reference: '#/...'}"
            " bindings and returning standalone document->schema resolvers."
        ),
        mechanistic_trace="Held-out F2 compiler generation for RFC 6901 JSON Pointer verified on real Twilio OpenAPI v1 schemas.",
        negative_compiler_mod=jed_f2,
    ))

    # Dev #5: HELD-OUT REPO/CATALOG Git `git/po/ko.po` F2 compiler application
    # (Note: git-ko is NOT in train AND NOT in eval-stage5-operators.py's 64 eval IDs!)
    ko_item = next(c for c in jed_dev_cats if c["key"] == "git/po/ko.po")
    ko_obs = t_report["cases"]["jed"][ko_item["key"]]
    ko_res = load_t(ko_obs["filename"])
    ko_wrong = load_t(ko_obs["wrong_specialization"]["filename"])
    dev_items.append(_build_lm_residual_task(
        task_id="futamura-f23/lm-mix/jed/apply-f2-git-ko",
        split="dev", engine_family="lm-mix-f2-apply-target",
        lineage="jed/git-ko",
        oss_repo=ko_item["provenance"]["repo"], oss_commit=ko_item["provenance"]["revision"],
        oss_license=ko_item["provenance"]["license"],
        provenance=jed_prov + [ko_item["provenance"]],
        compiler_mod=jed_f2, guest_desc=ko_item["guest"], bindings_obj=ko_item["bindings"],
        residual_mod=ko_res, wrong_residual_mod=ko_wrong, target_param="n",
        public_cases=[_cli_case({"target_param": "n", "samples": [{"args": s["args"]} for s in ko_item["samples"][:12]]},
                                [s["expected"] for s in ko_item["samples"][:12]])],
        private_cases=[_cli_case({"target_param": "n", "samples": [{"args": s["args"]} for s in ko_item["samples"][12:]]},
                                 [s["expected"] for s in ko_item["samples"][12:]])],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Apply the frozen F2 Jed plural compiler (src://compiler_entry.ir.json) to the held-out "
            "Git PO catalog git/po/ko.po (src://guest.json, src://bindings.json) and emit the "
            "standalone count->plural-index residual."
        ),
        mechanistic_trace="Held-out Git PO catalog F2 compiler application matching all 207 libintl observations.",
    ))

    # Dev #6: HELD-OUT lm.mix F3 generator window (window 03, disjoint from train 00/01/02)
    # Verified end-to-end on WHOLLY HELD-OUT INTERPRETERS `developit/dlv` (public) & `Similix/Mixwell` (private)!
    dlv_subjs = p_report["panel"]["dlv"]["subjects"]
    f3_held_pub = _cli_case(
        {
            "chains": [
                {
                    "interpreter": dlv_interp,
                    "target_param": "data",
                    "compilations": [
                        {"bindings": {"parts": dlv_subjs["scriptsTest"]["parts"]},
                         "samples": [{"args": [c["document"]]} for c in dlv_subjs["scriptsTest"]["cases"]]},
                    ],
                },
            ],
        },
        [[[c["expected"] for c in dlv_subjs["scriptsTest"]["cases"]]]],
    )
    f3_held_priv = _cli_case(
        {
            "chains": [
                {
                    "interpreter": mw_interp,
                    "target_param": "vals",
                    "compilations": [
                        {"bindings": {"program": app_mw_datum},
                         "samples": [{"args": [_tag_mw(f)]} for f in mw_fixtures]},
                    ],
                },
            ],
        },
        [[mw_expected]],
    )
    dev_items.append(_build_lm_f3_window_task(
        task_id="futamura-f23/lm-mix/cogen-self/f3-window-03-held",
        split="dev", engine_family="lm-mix-f3-self-window",
        lineage="lm-mix-cogen/window-03-held",
        oss_repo=dlv_pin["repo"], oss_commit=dlv_pin["revision"], oss_license=dlv_pin["license"],
        provenance=[dlv_pin, mw_prov[0]],
        mix_source=pure_mix_src, generator_mod=pure_gen,
        layout=pure_f3_layout, all_windows=pure_f3_windows, window_index=3,
        public_cases=[f3_held_pub],
        private_cases=[f3_held_priv],
        eval_mjs=eval_mjs,
        prompt_intro=(
            "Perform the Third Futamura Projection (F3) by self-applying lm.mix (src://mix.js) "
            "to itself (fixed program M, inner binding {program: M}) to construct held-out window 03 "
            "of the compiler generator G's entry procedure mix_0(bindings)."
        ),
        mechanistic_trace=(
            "Held-out F3 self-application window 03 assembles G and verifies full 3-stage compilation "
            "on wholly held-out interpreters developit/dlv and Similix/Mixwell."
        ),
    ))

    return train_items, dev_items


# ---------------------------------------------------------------------------
# 5. Live TransformRepoEnv Stepping, Teacher Trajectory Generation & Controls
# ---------------------------------------------------------------------------

def _read_all_sources(env: Any, workspace_files: dict[str, str]) -> int:
    """Read every source file in src:// via repo.read, packing small/medium files into clean batches."""
    turns = 0
    small_files: list[tuple[str, str]] = []
    large_files: list[tuple[str, str]] = []
    for name in sorted(workspace_files):
        body = workspace_files[name]
        if len(body.encode("utf-8")) <= 5000:
            small_files.append((name, body))
        else:
            large_files.append((name, body))

    # Pack small/medium files into batches of <= 6200 raw bytes (max 6 files per batch)
    batch: list[tuple[str, str]] = []
    batch_bytes = 0
    def _flush_batch() -> None:
        nonlocal turns, batch, batch_bytes
        if not batch:
            return
        if len(batch) == 1:
            req = {"path": f"src://{batch[0][0]}", "mode": "file", "maxBytes": 6500}
            res = env.step(format_tool_call("repo.read", req)).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on {batch[0][0]}: {res}")
            turns += 1
        else:
            req = {"requests": [{"path": f"src://{n}", "mode": "file", "maxBytes": 5500} for n, _ in batch]}
            res = env.step(format_tool_call("repo.read", req)).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on batch: {res}")
            turns += 1
            # If any sub-item asked to retry separately, read it individually
            retry_from = res.get("retryFrom")
            results = res.get("results") or []
            for idx_item, (n, _) in enumerate(batch):
                need_retry = (retry_from is not None and idx_item >= retry_from) or (
                    idx_item < len(results) and not results[idx_item].get("ok")
                )
                if need_retry:
                    r2 = env.step(format_tool_call("repo.read", {"path": f"src://{n}", "mode": "file", "maxBytes": 6500})).tool_result
                    if not r2.get("ok"):
                        raise RuntimeError(f"repo.read retry failed on {n}: {r2}")
                    turns += 1
        batch, batch_bytes = [], 0

    for name, body in small_files:
        b_len = len(body.encode("utf-8"))
        if batch and (len(batch) >= 6 or batch_bytes + b_len > 5200):
            _flush_batch()
        batch.append((name, body))
        batch_bytes += b_len
    _flush_batch()

    # Read larger files with clean pagination (using maxBytes=7000 to stay compact in turns)
    for name, body in large_files:
        req: dict[str, Any] = {"path": f"src://{name}", "mode": "file", "maxBytes": 7000}
        for _ in range(25):
            res = env.step(format_tool_call("repo.read", req)).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on {name}: {res}")
            turns += 1
            if not res.get("truncated"):
                break
            nxt = res.get("nextCursor")
            if not nxt or nxt == req.get("cursor"):
                raise RuntimeError(f"pagination stalled on {name}")
            req["cursor"] = nxt
    return turns


def run_env_episode(
    row: dict[str, Any],
    edit_spec: dict[str, Any],
    *,
    store: Path,
    read_sources: bool = True,
    submit_text: str = "Submit the verified specialized artifact.",
    expect_pass: bool = True,
) -> dict[str, Any]:
    """Step a single task through live TransformRepoEnv and return verification receipt + messages."""
    with tempfile.TemporaryDirectory(prefix="f23_env_") as td:
        with create_interactive_env(
            row,
            artifact_dir=Path(td),
            repo_store=store,
            max_turns=40,
            obs_role="tool",
        ) as env:
            if read_sources:
                _read_all_sources(env, row["verifier"]["workspace_files"])

            edit_entry: dict[str, Any] = {"file": "dst://" + edit_spec["edit_file"]}
            if "json_content" in edit_spec:
                edit_entry["json_content"] = edit_spec["json_content"]
            else:
                edit_entry["content"] = edit_spec["content"]

            edit_res = env.step(format_tool_call("repo.edit", {"edits": [edit_entry]})).tool_result
            if not edit_res.get("ok"):
                raise RuntimeError(f"{row['id']}: repo.edit failed: {edit_res}")

            test_res = env.step(format_tool_call("repo.run_test", {})).tool_result
            final_res = env.step(submit_text)
            passed = bool(final_res.passed)
            if expect_pass and not (test_res.get("passed") and passed):
                raise RuntimeError(
                    f"{row['id']}: expected PASS but got test={test_res.get('passed')} "
                    f"({test_res.get('reason')}, diff={test_res.get('public_diff')}) "
                    f"final={passed} ({final_res.metrics.get('reason')})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control unexpectedly PASSED!")
            return {
                "passed": passed,
                "public_passed": bool(test_res.get("passed")),
                "public_reason": test_res.get("reason"),
                "final_reason": final_res.metrics.get("reason"),
                "score": float(final_res.reward),
                "verified_cases": final_res.metrics.get("verified_cases"),
                "artifact": final_res.metrics.get("artifact"),
                "messages": copy.deepcopy(env.messages),
            }


def load_existing_stage5_ids() -> tuple[set[str], set[str]]:
    """Load all 64 eval-stage5-operators.py IDs and all specialist-inputs.json train IDs."""
    spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    eval_tasks, _ = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])
    eval_ids: set[str] = set()
    for t in eval_tasks:
        for k in ("id", "task_id", "_eval_id"):
            if t.get(k):
                eval_ids.add(str(t[k]))

    train_ids: set[str] = set()
    manifest = json.loads((REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json").read_text(encoding="utf-8"))
    for pools in manifest.get("specialists", {}).values():
        for items in pools.values():
            for it in items:
                p = REPO_ROOT / it["path"]
                if not p.is_file():
                    continue
                for line in p.open(encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    for k in ("id", "task_id"):
                        if r.get(k):
                            train_ids.add(str(r[k]))
    return eval_ids, train_ids


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"

    print("[1/5] Building real-OSS interactive F2/F3 task definitions...", flush=True)
    train_items, dev_items = build_all_tasks()
    print(f"      Built {len(train_items)} train tasks and {len(dev_items)} dev tasks.", flush=True)

    # Disjointness assertions
    train_id_set = {r["id"] for r, _, _ in train_items}
    dev_id_set = {r["id"] for r, _, _ in dev_items}
    assert len(train_id_set) == len(train_items), "duplicate train IDs"
    assert len(dev_id_set) == len(dev_items), "duplicate dev IDs"
    assert not (train_id_set & dev_id_set), f"train/dev overlap: {train_id_set & dev_id_set}"

    eval_ids, existing_train_ids = load_existing_stage5_ids()
    assert not (dev_id_set & eval_ids), f"dev overlaps eval-stage5-operators.py: {dev_id_set & eval_ids}"
    assert not (train_id_set & eval_ids), f"train overlaps eval-stage5-operators.py: {train_id_set & eval_ids}"
    assert not (dev_id_set & existing_train_ids), f"dev overlaps specialist-inputs.json: {dev_id_set & existing_train_ids}"
    print(f"      Zero overlap confirmed against {len(eval_ids)} Stage 5 eval IDs and {len(existing_train_ids)} existing train IDs.", flush=True)

    # Load real Inkling-2-Mini tokenizer & renderer for exact context-budget verification
    print("[2/5] Loading Inkling-2-Mini tokenizer & renderer for max_ctx=65536 audit...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL_NAME), tokenizer)

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    positive_receipts: dict[str, Any] = {}
    negative_receipts: dict[str, Any] = {}

    print("[3/5] Stepping ALL train tasks through live TransformRepoEnv + building teacher.jsonl...", flush=True)
    for idx, (row, ref, neg) in enumerate(train_items, 1):
        rec = run_env_episode(
            row, ref, store=store, read_sources=True,
            submit_text=ref["submit_text"], expect_pass=True,
        )
        teacher = {
            "id": row["id"] + "/native-reference",
            "task_id": row["id"],
            "split": "train",
            "operator": row["operator"],
            "projection": row["projection"],
            "stage": row["stage"],
            "engine_family": row["engine_family"],
            "language": row["language"],
            "source_language": row["source_language"],
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
            "provenance": row["provenance"],
            "view": "interactive",
            "passed": True,
            "source": "native_futamura_f23_interactive_reference",
            "artifact": rec["artifact"],
            "artifact_id": rec["artifact"]["artifact_id"],
            "mechanistic_trace": ref["mechanistic_trace"],
            "messages": rec["messages"],
        }
        datums, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, teacher, max_ctx=MAX_CTX,
        )
        if not datums or ctx_len > MAX_CTX or not any(
            any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums
        ):
            raise RuntimeError(f"{row['id']}: failed SFT datum / max_ctx audit (ctx_len={ctx_len})")

        # Also check max single assistant turn token length
        max_turn_toks = max(
            len(tokenizer.encode(str(m["content"]), add_special_tokens=False))
            for m in rec["messages"] if m["role"] == "assistant"
        )
        train_rows.append(row)
        teacher_rows.append(teacher)
        positive_receipts[row["id"]] = {
            "split": "train",
            "projection": row["projection"],
            "stage": row["stage"],
            "engine_family": row["engine_family"],
            "passed": rec["passed"],
            "public_passed": rec["public_passed"],
            "verified_cases": rec["verified_cases"],
            "turns": sum(1 for m in rec["messages"] if m["role"] == "assistant"),
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "used_json_content": "json_content" in ref,
        }
        print(
            f"      [train {idx:2d}/{len(train_items)}] PASS {row['id']} "
            f"(cases={rec['verified_cases']} turns={positive_receipts[row['id']]['turns']} "
            f"ctx={ctx_len} max_turn={max_turn_toks})",
            flush=True,
        )

    print("[4/5] Stepping ALL dev tasks through live TransformRepoEnv...", flush=True)
    for idx, (row, ref, neg) in enumerate(dev_items, 1):
        rec = run_env_episode(
            row, ref, store=store, read_sources=True,
            submit_text=ref["submit_text"], expect_pass=True,
        )
        probe_teacher = {"id": row["id"] + "/dev-audit", "messages": rec["messages"]}
        _, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, probe_teacher, max_ctx=MAX_CTX,
        )
        if ctx_len > MAX_CTX:
            raise RuntimeError(f"{row['id']}: dev trajectory exceeds max_ctx={MAX_CTX} ({ctx_len})")
        max_turn_toks = max(
            len(tokenizer.encode(str(m["content"]), add_special_tokens=False))
            for m in rec["messages"] if m["role"] == "assistant"
        )
        dev_rows.append(row)
        positive_receipts[row["id"]] = {
            "split": "dev",
            "projection": row["projection"],
            "stage": row["stage"],
            "engine_family": row["engine_family"],
            "passed": rec["passed"],
            "public_passed": rec["public_passed"],
            "verified_cases": rec["verified_cases"],
            "turns": sum(1 for m in rec["messages"] if m["role"] == "assistant"),
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_turn_toks),
            "used_json_content": "json_content" in ref,
        }
        print(
            f"      [dev   {idx:2d}/{len(dev_items)}] PASS {row['id']} "
            f"(cases={rec['verified_cases']} turns={positive_receipts[row['id']]['turns']} "
            f"ctx={ctx_len} max_turn={max_turn_toks})",
            flush=True,
        )

    print("[5/5] Running negative controls across EVERY engine family (assert passed == False)...", flush=True)
    seen_families: set[str] = set()
    for row, ref, neg in [*train_items, *dev_items]:
        fam = row["engine_family"]
        if fam in seen_families:
            continue
        seen_families.add(fam)
        neg_rec = run_env_episode(
            row, neg, store=store, read_sources=False,
            submit_text="Submit negative control artifact.", expect_pass=False,
        )
        negative_receipts[fam] = {
            "task_id": row["id"],
            "passed": neg_rec["passed"],
            "public_passed": neg_rec["public_passed"],
            "public_reason": neg_rec["public_reason"],
            "final_reason": neg_rec["final_reason"],
        }
        print(
            f"      [neg   {fam:26s}] REJECTED as expected on {row['id']} "
            f"(reason={str(neg_rec['final_reason'])[:90]})",
            flush=True,
        )

    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_ctx = [r["context_tokens"] for r in positive_receipts.values()]
    all_turn = [r["max_assistant_turn_tokens"] for r in positive_receipts.values()]
    report = {
        "outputs": {
            "train": {"path": str(out_dir / "train.jsonl"), "rows": len(train_rows), "sha256": train_sha},
            "dev": {"path": str(out_dir / "dev.jsonl"), "rows": len(dev_rows), "sha256": dev_sha},
            "teacher": {"path": str(out_dir / "teacher.jsonl"), "rows": len(teacher_rows), "sha256": teacher_sha},
        },
        "counts": {
            "train_total": len(train_rows),
            "dev_total": len(dev_rows),
            "teacher_total": len(teacher_rows),
            "train_by_projection": {
                p: sum(1 for r in train_rows if r["projection"] == p) for p in ("F2", "F3")
            },
            "dev_by_projection": {
                p: sum(1 for r in dev_rows if r["projection"] == p) for p in ("F2", "F3")
            },
            "engine_families": sorted(seen_families),
        },
        "context_budget": {
            "model": MODEL_NAME,
            "max_ctx": MAX_CTX,
            "observed_max_context_tokens": max(all_ctx),
            "observed_min_context_tokens": min(all_ctx),
            "observed_max_assistant_turn_tokens": max(all_turn),
            "all_fit_max_ctx": all(c <= MAX_CTX for c in all_ctx),
        },
        "disjointness": {
            "train_dev_overlap": 0,
            "dev_vs_stage5_eval_64_overlap": 0,
            "train_vs_stage5_eval_64_overlap": 0,
            "dev_vs_existing_specialist_train_overlap": 0,
        },
        "positive_verification": positive_receipts,
        "negative_controls": negative_receipts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps({
        "outputs": report["outputs"],
        "counts": report["counts"],
        "context_budget": report["context_budget"],
        "disjointness": report["disjointness"],
        "all_positive_passed": all(r["passed"] for r in positive_receipts.values()),
        "all_negative_rejected": all(not r["passed"] for r in negative_receipts.values()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
