// Proper lists are immutable host arrays. JSON strings at this ABI are Scheme symbols.
let fuel = 0;
function tick() {
    fuel = fuel - 1;
    if (fuel < 0) throw new Error("residual call budget exceeded");
}
function integer(value) {
    if (!Number.isSafeInteger(value)) throw new Error("expected bounded exact integer");
    return value;
}
function list(value) {
    if (!Array.isArray(value)) throw new Error("expected proper list");
    return value;
}
function boundary(value, depth) {
    if (depth > 12) throw new Error("ABI nesting limit");
    if (Array.isArray(value)) {
        if (value.length > 128) throw new Error("ABI list size limit");
        for (const child of value) boundary(child, depth + 1);
    } else if (typeof value === "string") {
        if (!/^[A-Za-z0-9_+*?&=<>!%:/.$~-]{1,64}$/.test(value)) throw new Error("unsupported symbol atom");
    } else if (typeof value !== "boolean") {
        integer(value);
    }
    return value;
}
function car(value) {
    if (!list(value).length) throw new Error("car of empty list");
    return value[0];
}
function cdr(value) {
    if (!list(value).length) throw new Error("cdr of empty list");
    return value.slice(1);
}
function cons(head, tail) {
    return [head].concat(list(tail));
}
function append(left, right) {
    return list(left).concat(list(right));
}
function isNull(value) {
    return Array.isArray(value) && value.length === 0;
}
function eqv(left, right) {
    if (Array.isArray(left) || Array.isArray(right)) {
        if (isNull(left) || isNull(right)) return isNull(left) && isNull(right);
        throw new Error("nonempty list identity outside the subset");
    }
    return left === right;
}
function memv(value, choices) {
    list(choices);
    for (var index = 0; index < choices.length; index++) {
        if (eqv(value, choices[index])) return choices.slice(index);
    }
    return false;
}
function not(value) {
    return value === false;
}
function add(left, right) {
    return integer(integer(left) + integer(right));
}
function sub(left, right) {
    return integer(integer(left) - integer(right));
}
function mul(left, right) {
    return integer(integer(left) * integer(right));
}
function exactDivide(left, right) {
    const a = integer(left);
    const b = integer(right);
    if (b === 0 || a % b !== 0) throw new Error("nonintegral or zero divisor");
    return integer(a / b);
}
function quotient(left, right) {
    return integer(Math.trunc(integer(left) / integer(right)));
}
function remainder(left, right) {
    return integer(integer(left) % integer(right));
}
function modulo(left, right) {
    const b = integer(right);
    const rem = remainder(left, b);
    if (rem === 0) return 0;
    return (rem < 0) === (b < 0) ? rem : add(rem, b);
}
function expt(base, exponent) {
    let a = integer(base);
    let b = integer(exponent);
    if (b < 0) throw new Error("inexact exponent");
    let value = 1;
    while (b > 0) {
        if (b % 2 === 1) value = mul(value, a);
        b = Math.trunc(b / 2);
        if (b > 0) a = mul(a, a);
    }
    return value;
}
function numEqual(a, b) { return integer(a) === integer(b); }
function less(a, b) { return integer(a) < integer(b); }
function lessEqual(a, b) { return integer(a) <= integer(b); }
function greater(a, b) { return integer(a) > integer(b); }
function greaterEqual(a, b) { return integer(a) >= integer(b); }
function isZero(value) { return integer(value) === 0; }
function isEven(value) { return integer(value) % 2 === 0; }
function isOdd(value) { return integer(value) % 2 !== 0; }
function abs(value) { return integer(Math.abs(integer(value))); }
function checkArity(arguments, expected) {
    if (arguments.length !== expected) throw new Error("unexpected workload argument count");
    fuel = 640;
    return boundary(arguments, 0);
}
function output(value) {
    return boundary(value, 0);
}

// Each local recursive procedure owns one table in its defining activation.
// The lowered subset uses immutable proper lists, symbols and exact numbers.
function memoTable() {
    return {entries: Object.create(null), count: 0};
}
function memoCall(table, args, compute) {
    const key = JSON.stringify(args);
    if (Object.hasOwn(table.entries, key)) return table.entries[key];
    const value = compute();
    if (table.count < 4096) {
        table.entries[key] = value;
        table.count = table.count + 1;
    }
    return value;
}
