function operation(draft, keyword, state) {
    if (keyword === "contains") {
        if (!state.array || !state.present) return true;
        const modern = draft !== "draft7";
        const low = modern ? (state.minContains ?? 1) : 1;
        const high = modern ? (state.maxContains ?? Infinity) : Infinity;
        let count = 0;
        for (const match of state.matches) {
            if (match) count++;
        }
        return count >= low && count <= high;
    }
    if (state.keys === null) return true;
    const requirements = draft === "draft7" ? state.dependencies : state.dependentRequired;
    for (const trigger of Object.keys(requirements ?? {})) {
        const required = requirements[trigger];
        if (state.keys.includes(trigger) && required.some(name => !state.keys.includes(name))) return false;
    }
    return true;
}
module.exports = operation;
