module.exports = function validate(draft, schema, value) {
    function run(node, data) {
        if (typeof node === "boolean") return node;
        if ("minimum" in node && typeof data === "number" && data < node.minimum) return false;
        if ("multipleOf" in node && typeof data === "number" && data % node.multipleOf !== 0) return false;
        if ("const" in node && data !== node.const) return false;
        if (node.type === "null" && data !== null) return false;
        if ("if" in node && !run(node.if, data) && "else" in node && !run(node.else, data)) return false;
        if (Array.isArray(data)) {
            if ("items" in node && !data.every(item => run(node.items, item))) return false;
            if ("contains" in node) {
                const count = data.filter(item => run(node.contains, item)).length;
                const low = draft === "draft7" ? 1 : (node.minContains ?? 1);
                const high = draft === "draft7" ? Infinity : (node.maxContains ?? Infinity);
                if (count < low || count > high) return false;
            }
        }
        if (data !== null && typeof data === "object" && !Array.isArray(data)) {
            const names = Object.keys(data);
            if ((node.required ?? []).some(name => !names.includes(name))) return false;
            const requirements = draft === "draft7" ? node.dependencies : node.dependentRequired;
            for (const trigger of Object.keys(requirements ?? {})) {
                const required = requirements[trigger];
                if (names.includes(trigger) && required.some(name => !names.includes(name))) return false;
            }
        }
        return true;
    }
    return run(schema, value);
};
