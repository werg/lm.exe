# Encode and execute grid languages from operational descriptions

The four languages are Circute, REDGREEN, Conway Life and Wireworld. For each, the encoder sees its original ALPACA state and transition definitions and an upstream board with a native observation. It produces a reusable host JavaScript or positional pseudocode interpreter. The query board and generation count arrive at Apply time. The oracle runs the pinned upstream ALPACA interpreter in a fresh namespace and returns the complete occupied bounding rectangle and its origin on the infinite plane. All four artifacts implement synchronous updates. The REDGREEN observation contract fixes each probabilistic guess to the supplied bit.

The 108 training rows contain eight interpreter targets and 100 applications, covering 25 distinct train boards at one and three generations in two representations. Seven distinct boards supply 28 held prompts. They include Golly's NOT and OR circuits, ALPACA's separately distributed embedded Life programs, and held boards from the Circute and REDGREEN projects. The Wireworld training circuits come from the separate yackx implementation. Exercism supplies the Life training matrices; every one-tick native frame also matched its authored expected matrix within the original viewport. Real-world coordinates outside that viewport are retained. The nonportable historical collection of unattributed Life and Wireworld patterns is excluded. Switching neighborhood reads to the active write grid changes 42 training observations and all 14 held observations. The standard grader rejected each changed output. [Native and renderer receipt](observed.json)

The cross-play shard gives the same board and two-generation budget to both the Wireworld and Circute interpreters. It keeps six training rows on three circuits and four held prompts on two Golly circuits for which the real rules disagree. Both the yackx Python engine and the Circute JavaScript engine with its original yoob playfield independently reproduced their respective ALPACA observations at both generations. The OPSD teacher receives the intermediate frame. The student's prompt contains only the executable interpreter and the query. [Cross-play receipt](crossplay-observed.json)

Run the following from the repository root. Each successful board capture has a checkpoint keyed by its input, source revision, interpreter, oracle and VM. The source manifest keeps held query and answer files separate from the registered training shards.

```sh
export PYTHONPATH=training:tools/operator_portfolio:tools/polyglot_farm/breadth/published_guests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv-tinker/bin/python tools/polyglot_farm/breadth/cellular/course.py
.venv-tinker/bin/python tools/polyglot_farm/breadth/cellular/crossplay.py
```
