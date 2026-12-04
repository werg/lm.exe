# Effectful shared-IR self-application

The same shared-IR mixer used for the pure panels specializes the pinned Ethan McTague JavaScript Brainfuck interpreter for its own cat.bf and Pablo Jorge's programs/666.bf. The port retains the interpreter loop and all eight instruction cases. It exposes the existing tape as a caller-owned object, replaces the ByteList class's get and set methods with their first-order equivalents, and supplies the upstream bracket table as a second static binding. The adapter reads stdin.txt and writes the returned output to stdout.txt through runtime filesystem capabilities. [Pinned interpreter and guest](https://github.com/emctague/brainfuck-code/tree/908553704f6fef8a23a6f1017005927946d491fe) · [Second pinned guest](https://github.com/pablojorge/brainfuck/blob/153924714ae5e569ec39dcf0c0a5b5ae33600cc6/programs/666.bf)

The mixer now traverses switch clauses and residualizes their original order, branch tests, fall-through and break statements. The exercised subset allows lexical blocks inside cases and rejects direct case-level declarations, which can introduce shared lexical scope across cases. Parameters marked dynamic stay dynamic during both constant folding of first-order calls and variant construction. A static binding for such an entry parameter is rejected. This keeps the caller's tape out of the static JSON heap and retains its identity during dynamic helper calls.

The native oracle executes the original interpreter in Node.js with instrumentation for supplying and observing the ByteList, and validates the output of the instrumented interpreter against the untouched original when it uses its default empty tape. It reads a real input file and writes actual output bytes. Each route runs with a separate input and filesystem world in Bubblewrap. The verifier compares the returned string, the final caller-owned tape, every file's bytes, and the order of the single read and write. The runner generated the F2 compiler and F3 compiler independently, and they matched byte for byte. All three target routes also matched byte for byte per guest.

The panel yielded 36 matching target executions across twelve dynamic cases. All three projection routes rejected attempted static tape binding for each guest. Running a target without a runtime world tripped the staging guard. Removing only its output write preserved the return value and the final tape in all twelve controls, and the missing output file exposed the defect. The compiler stages run without a runtime world. The residual still holds the fixed source as data and dispatches at runtime because the loop counter depends on the tape; the panel does not measure dispatch elimination or support for arbitrary mutable static values.

The archived observation records code size and per-case timing and call counts. The target call counts match those of the generic interpreter. The measurements include real filesystem overhead and do not establish a speedup.

```sh
node tools/futamura/lm_mix/effect/replay.mjs runs/lm-mix-effect
```

The course Compile prompt supplies the actual interpreter IR and pinned program and bracket-table bindings. It omits runtime worlds. The grader runs a submitted residual on two additional native inputs per guest that have no Apply prompts. Each genuine residual passes both. A different guest's residual and a residual with its write removed each fail both. [Stage17 course and grading details](../../effect-course.md)

[Measured observations](evidence/observed.json) · [Exact executed modules and upstream notices](evidence/artifacts.tar.xz)
