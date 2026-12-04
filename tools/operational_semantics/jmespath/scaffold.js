function object(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function truth(value) {
    if (value === null || value === false || value === "") return false;
    if (Array.isArray(value)) return value.length !== 0;
    if (object(value)) return Object.keys(value).length !== 0;
    return true;
}

function equal(left, right) {
    if (left === right) return true;
    if (Array.isArray(left) && Array.isArray(right)) {
        return left.length === right.length && left.every((item, index) => equal(item, right[index]));
    }
    if (object(left) && object(right)) {
        const keys = Object.keys(left);
        return keys.length === Object.keys(right).length &&
            keys.every(key => Object.hasOwn(right, key) && equal(left[key], right[key]));
    }
    return false;
}

function compare(kind, left, right) {
    if (kind === "eq") return equal(left, right);
    if (kind === "ne") return !equal(left, right);
    if (typeof left !== typeof right || (typeof left !== "number" && typeof left !== "string")) return null;
    if (kind === "gt") return left > right;
    if (kind === "gte") return left >= right;
    if (kind === "lt") return left < right;
    if (kind === "lte") return left <= right;
    throw new Error("unsupported comparator");
}

function evaluate(node, value) {
    const children = node.children;
    const type = node.type;
    if (type === "current" || type === "identity") return value;
    if (type === "field") return object(value) && Object.hasOwn(value, node.value) ? value[node.value] : null;
    if (type === "literal") return node.value;
    if (type === "index") {
        if (!Array.isArray(value)) return null;
        const index = node.value < 0 ? value.length + node.value : node.value;
        return index >= 0 && index < value.length ? value[index] : null;
    }
    if (type === "subexpression" || type === "pipe" || type === "index_expression") {
        let result = value;
        for (const child of children) result = evaluate(child, result);
        return result;
    }
    if (type === "and_expression" || type === "or_expression") {
        const left = evaluate(children[0], value);
        const useRight = type === "and_expression" ? truth(left) : !truth(left);
        return useRight ? evaluate(children[1], value) : left;
    }
    if (type === "not_expression") return !truth(evaluate(children[0], value));
    if (type === "comparator") {
        return compare(node.value, evaluate(children[0], value), evaluate(children[1], value));
    }
    if (type === "multi_select_list" || type === "multi_select_dict") {
        if (value === null) return null;
        if (type === "multi_select_list") return children.map(child => evaluate(child, value));
        return Object.fromEntries(children.map(child => [child.value, evaluate(child.children[0], value)]));
    }
    const base = evaluate(children[0], value);
    if (type === "flatten") return operation("flatten", base);
    if (type === "projection" || type === "value_projection" || type === "filter_projection") {
        let input = base;
        if (type === "value_projection") input = object(base) ? Object.values(base) : null;
        const project = item => evaluate(children[1], item);
        const predicate = item => truth(evaluate(children[2], item));
        return operation(type === "filter_projection" ? "filter" : "project", input, project, predicate);
    }
    throw new Error("unsupported syntax");
}

module.exports = evaluate;
