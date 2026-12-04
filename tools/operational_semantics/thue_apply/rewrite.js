// Deterministic fragment of the pinned Thue C interpreter.
module.exports = function apply(program, input) {
  const rightmost = false;
  const rules = [];
  let state = "";
  let initialized = false;
  for (const line of program.split("\n")) {
    if (initialized) {
      state += line;
      continue;
    }
    const separator = line.indexOf("::=");
    if (separator < 0) continue;
    const lhs = line.slice(0, separator);
    if (!lhs.trim()) initialized = true;
    else rules.push([lhs, line.slice(separator + 3)]);
  }
  const lines = input.split("\n");
  let nextInput = 0;
  let output = "";
  const trace = [];
  for (var step = 0; step < 512; step++) {
    let at = -1;
    let active = -1;
    for (var i = 0; i < rules.length; i++) {
      const match = rightmost ? state.lastIndexOf(rules[i][0]) : state.indexOf(rules[i][0]);
      if (match >= 0 && (at === -1 || (rightmost ? match >= at : match < at))) {
        at = match;
        active = i;
      }
    }
    if (active < 0) return {state, output, trace};
    const lhs = rules[active][0];
    let rhs = rules[active][1];
    if (rhs.startsWith("~")) {
      output += rhs.slice(1) + "\n";
      rhs = "";
    } else if (rhs === ":::") {
      rhs = lines[nextInput];
      nextInput++;
    }
    state = state.slice(0, at) + rhs + state.slice(at + lhs.length);
    if (trace.length < 6) trace.push([active, at, state]);
  }
  throw Error("outside bounded deterministic fragment");
};
