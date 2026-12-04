function operation(draft, keyword, state) {
  if (keyword === "contains") {
    if (!state.present) return true;
    if (!state.array) return true;
    var matches = state.matches || [];
    var count = 0;
    for (var i = 0; i < matches.length; i++) {
      if (matches[i]) count++;
    }
    var min = 1;
    if (state.minContains !== undefined) min = state.minContains;
    var max = Infinity;
    if (state.maxContains !== undefined) max = state.maxContains;
    return count >= min && count <= max;
  }
  if (keyword === "dependentRequired") {
    var deps = state.dependentRequired || state.dependencies || {};
    var keys = state.keys || [];
    var keySet = {};
    for (var j = 0; j < keys.length; j++) keySet[keys[j]] = true;
    var depKeys = Object.keys(deps);
    for (var k = 0; k < depKeys.length; k++) {
      var depKey = depKeys[k];
      if (keySet[depKey]) {
        var required = deps[depKey] || [];
        for (var m = 0; m < required.length; m++) {
          if (!keySet[required[m]]) return false;
        }
      }
    }
    return true;
  }
  return true;
}

module.exports = function validate(draft, schema, value) {
    function run(node, data) {
        if (typeof node === "boolean") return node;
        if ("minimum" in node && typeof data === "number" && data < node.minimum) return false;
        if ("multipleOf" in node && typeof data === "number" && data % node.multipleOf !== 0) return false;
        if ("const" in node && data !== node.const) return false;
        if (node.type === "null" && data !== null) return false;
        if ("if" in node && !run(node.if, data) && "else" in node && !run(node.else, data)) return false;
        const array = Array.isArray(data);
        if (array && "items" in node && !data.every(item => run(node.items, item))) return false;
        const present = "contains" in node;
        const matches = array && present ? data.map(item => run(node.contains, item)) : [];
        const contains = {array, present, matches};
        if ("minContains" in node) contains.minContains = node.minContains;
        if ("maxContains" in node) contains.maxContains = node.maxContains;
        if (!operation(draft, "contains", contains)) return false;
        const keys = !array && data !== null && typeof data === "object" ? Object.keys(data) : null;
        if (keys !== null && (node.required ?? []).some(name => !keys.includes(name))) return false;
        const dependencies = {keys};
        if ("dependencies" in node) dependencies.dependencies = node.dependencies;
        if ("dependentRequired" in node) dependencies.dependentRequired = node.dependentRequired;
        return operation(draft, "dependentRequired", dependencies);
    }
    return run(schema, value);
};
