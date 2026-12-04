"""Checked lowering for the pinned durationpy package's datetime ABI."""

import ast
import json

from lower import Lower
from tinker_multimodal.pseudo_runner import run


# Python timedelta values cross the JSON call boundary as normalized fields.
# Keeping the fields separate also avoids losing microseconds on long durations.
BODY = r"""
function DurationError(message) {
  const err = new Error(message);
  err.name = "DurationError";
  return err;
}

function decimalDigits(text) {
  let converted = "";
  for (const char of text) {
    if (char === ".") {
      converted += char;
    } else {
      const current = char.codePointAt(0);
      let first = current;
      while (/^\p{Nd}$/u.test(String.fromCodePoint(first - 1))) first -= 1;
      converted += String((current - first) % 10);
    }
  }
  return converted;
}

function timedelta(microseconds) {
  const daySize = 86400000000;
  let rounded = Math.floor(microseconds);
  const fraction = microseconds - rounded;
  if (fraction > 0.5 || (fraction === 0.5 && rounded % 2 !== 0)) rounded += 1;
  let remainder = rounded % daySize || 0;
  if (remainder < 0) remainder += daySize;
  const days = Math.floor(rounded / daySize) || 0;
  return {days, seconds: Math.floor(remainder / 1000000), microseconds: remainder % 1000000};
}

function from_str(duration) {
  const original = duration;
  if (duration === "0" || duration === "+0" || duration === "-0") return timedelta(0);
  let sign = 1;
  if (duration[0] === "+" || duration[0] === "-") {
    if (duration[0] === "-") sign = -1;
    duration = duration.slice(1);
  }
  if (!duration) throw DurationError("Invalid duration " + original);

  let total = 0;
  let pos = 0;
  while (pos < duration.length) {
    const match = /^([\p{Nd}.]+)([a-zµμ]+)/u.exec(duration.slice(pos));
    if (!match) throw DurationError("Invalid duration " + original);
    pos += match[0].length;
    const value = match[1];
    const unit = match[2];
    if (!Object.hasOwn(units, unit)) throw DurationError("Unknown unit " + unit + " in duration " + original);
    const parsed = Number(decimalDigits(value));
    if (Number.isNaN(parsed)) throw DurationError("Invalid value " + value + " in duration " + original);
    total += parsed * units[unit];
  }

  const result = timedelta(sign * total / 1000);
  if (!Number.isFinite(result.days) || Math.abs(result.days) > 999999999) {
    throw DurationError("Duration out of range: " + original);
  }
  return result;
}

function small(microseconds) {
  if (!microseconds) return "0";
  const milliseconds = Math.floor(microseconds / 1000);
  const micros = microseconds % 1000;
  return (milliseconds ? String(milliseconds) + "ms" : "") + (micros ? String(micros) + "us" : "");
}

function to_str(delta, extended=false) {
  let days = delta.days;
  let seconds = delta.seconds;
  let micros = delta.microseconds;
  let sign = "";
  if (days < 0) {
    sign = "-";
    days = -days;
    if (seconds || micros) {
      days -= 1;
      seconds = 86400 - seconds;
      if (micros) {
        seconds -= 1;
        micros = 1000000 - micros;
      }
    }
  }

  if (!days && !seconds) return sign + small(micros);
  let result = "";
  if (extended) {
    const years = Math.floor(days / 365);
    days %= 365;
    const months = Math.floor(days / 30);
    days %= 30;
    if (years) result += String(years) + "y";
    if (months) result += String(months) + "mm";
    if (days) result += String(days) + "d";
  } else {
    seconds += days * 86400;
  }
  const hours = Math.floor(seconds / 3600);
  seconds %= 3600;
  const minutes = Math.floor(seconds / 60);
  seconds %= 60;
  if (hours) result += String(hours) + "h";
  if (minutes) result += String(minutes) + "m";
  if (micros) result += String(seconds) + "." + String(micros).padStart(6,"0").replace(/0+$/,"") + "s";
  else if (seconds) result += String(seconds) + "s";
  return sign + result;
}

module.exports = {from_str, to_str, DurationError};
"""


def integer(node, bindings):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return integer(node.left, bindings) * integer(node.right, bindings)
    if isinstance(node, ast.Name):
        return bindings[node.id]
    raise ValueError(f"unrecognized duration unit expression at line {node.lineno}")


def translate(sources):
    entry = "durationpy/__init__.py"
    implementation = "durationpy/duration.py"
    tree = ast.parse(sources[implementation])
    bindings = {}
    for item in tree.body:
        if not isinstance(item, ast.Assign):
            continue
        target, = item.targets
        if target.id == "units":
            units = {ast.literal_eval(k): integer(v, bindings)
                     for k, v in zip(item.value.keys, item.value.values, strict=True)}
            break
        bindings[target.id] = integer(item.value, bindings)
    else:
        raise ValueError("pinned unit map absent")
    # DurationError remains the native outcome name. Only functions enter the call interface.
    root = Lower(entry, sources[entry], sources)
    return {
        entry: run("compile", source=root.emit(), compactData=True),
        implementation: run("compile", source="const units=" + json.dumps(units) + ";\n" + BODY, compactData=True),
    }
