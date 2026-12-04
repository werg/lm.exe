function operation(kind, base, project, predicate) {
    if (!Array.isArray(base)) return null;
    const result = [];
    for (const item of base) {
        if (kind === "flatten") {
            if (Array.isArray(item)) {
                for (const element of item) result.push(element);
            } else {
                result.push(item);
            }
        } else if (kind === "project" || predicate(item)) {
            const value = project(item);
            if (value !== null) result.push(value);
        }
    }
    return result;
}
module.exports = operation;
