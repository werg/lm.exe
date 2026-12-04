"""Generate synchronous cell transitions from the pinned ALPACA parser's AST."""

import json


def transitions(module):
    from alpaca.analysis import construct_representation_map, state_defn_is_a

    by_id = {node.id: node for node in module.defns}
    chars = {state: ch for ch, state in construct_representation_map(module).items()}
    assert next(iter(chars.values())) == " "

    def atom(node):
        if node.type == "StateRefEq":
            return json.dumps(chars[node.id])
        assert node.type == "StateRefRel" and max(map(abs, node.value)) <= 1
        return "read(%d,%d)" % tuple(node.value)

    def members(node):
        return "".join(
            ch
            for key, ch in chars.items()
            if state_defn_is_a(module, by_id[key], node.id)
        )

    def condition(node):
        if node.type == "Relational":
            if node.rhs.type == "ClassDecl":
                return f"{json.dumps(members(node.rhs))}.includes({atom(node.lhs)})"
            return f"({atom(node.lhs)} === {atom(node.rhs)})"
        if node.type == "Adjacency":
            assert {tuple(x.value) for x in node.nbhd.children} == {
                (x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y
            }
            states = (
                members(node.rel)
                if node.rel.type == "ClassDecl"
                else chars[node.rel.id]
            )
            return f"(count({json.dumps(states)}) >= {int(node.count)})"
        if node.type == "BoolOp":
            op = {"or": "||", "and": "&&", "xor": "!=="}[node.op]
            return f"({condition(node.lhs)} {op} {condition(node.rhs)})"
        if node.type == "Not":
            return f"!({condition(node.expr)})"
        assert node.type == "BoolLit"
        return {"true": "true", "false": "false", "guess": "input.guess"}[node.value]

    def ordered_rules(node, visited):
        yield from node.rules
        for parent in node.classes:
            if parent.id not in visited:
                visited.add(parent.id)
                yield from ordered_rules(by_id[parent.id], visited)

    block = ["switch (value) {"]
    for state, ch in chars.items():
        block.append(f"case {json.dumps(ch)}:")
        for rule in ordered_rules(by_id[state], set()):
            block.append(
                f"  if ({condition(rule.expr)}) {{ value = {atom(rule.state_ref)}; break; }}"
            )
        block.append("  break;")
    return "\n".join(block + ["}"])
