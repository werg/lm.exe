import {readFileSync} from "node:fs";
import {instantiate} from "../lm_pseudo/core.mjs";

const {ir, programs} = JSON.parse(readFileSync(0, "utf8"));
const node = (op, fields) => ({op, ...fields});
const get = name => node("get", {name});
const lit = value => node("literal", {value});
const call = (name, args) => node("call", {callee: get(name), args});
const watched = new Map([
    ["evaluate", ["node", "value"]],
    ["operation", ["kind", "base"]],
]);
const module = structuredClone(ir);
for (const [name, params] of watched) {
    const matches = module.body.filter(item => item.op === "define" && item.name === name);
    if (matches.length !== 1 || matches[0].params.slice(0, params.length).map(x => x.name).join() !== params.join()) {
        throw new Error("frozen interpreter interface changed");
    }
    const fn = matches[0];
    const frame = "__traceFrame";
    if (JSON.stringify(fn).includes(frame)) throw new Error("trace binding collision");
    function exits(item) {
        if (Array.isArray(item)) return item.map(exits);
        if (!item || typeof item !== "object" || ["define", "function"].includes(item.op)) return item;
        if (item.op === "return") {
            return {...item, value: call("__leave", [get(frame), item.value])};
        }
        return Object.fromEntries(Object.entries(item).map(([key, value]) => [key, exits(value)]));
    }
    fn.body.body = [
        node("declare", {kind: "const", bindings: [{
            binding: {name: frame}, value: call("__enter", [lit(name), ...params.map(get)]),
        }]}),
        ...fn.body.body.map(exits),
    ];
}

function trace(args) {
    const stack = [];
    const frames = [];
    let snapshotBytes = 0;
    function snapshot(value) {
        const raw = JSON.stringify(value);
        if (raw === undefined) throw new Error("traced instruction did not return JSON");
        snapshotBytes += Buffer.byteLength(raw);
        if (snapshotBytes > 96_000) throw new Error("trace output bound exceeded");
        return JSON.parse(raw);
    }
    const globals = {
        __enter(name, first, second) {
            if (frames.length >= 192) throw new Error("trace frame bound exceeded");
            const id = frames.length;
            frames.push({id, parent: stack.at(-1) ?? null, name, args: snapshot([first, second])});
            stack.push(id);
            return id;
        },
        __leave(id, value) {
            if (stack.pop() !== id) throw new Error("residual trace stack mismatch");
            frames[id].value = snapshot(value);
            return value;
        },
    };
    const executor = instantiate({entry: module}, "entry", {globals}).exports;
    const value = executor(...args);
    if (stack.length) throw new Error("unterminated trace frames");
    return {value, frames};
}
const results = programs.map(args => {
    try { return trace(args); }
    catch (error) { return {error: error.message}; }
});
process.stdout.write(JSON.stringify(results));
