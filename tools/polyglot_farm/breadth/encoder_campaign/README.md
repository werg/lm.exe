# Paired guest interpreter campaign

This collector freezes reusable JavaScript host modules and executable
positional `lm.pseudo/1` modules before loading published guest fixtures.
Each Encode target names a bounded language and supplies only public native
examples. Its paired Apply rows bind the frozen interpreter and distinct
guest arguments. The host target uses the ordinary JavaScript module ABI.
The positional target compiles through the repository's shared lowerer
and executes through the shared IR evaluator.

| Family | Operational step that a substitution tests |
| --- | --- |
| Brainfuck | Reduce arithmetic to eight-bit tape cells |
| Befunge | Advance past one instruction on a bridge |
| Deadfish | Reset exactly at the two accumulator sentinels |
| Underload | Concatenate quoted values in stack order |
| `///` | Keep replacing the first match until no match remains |
| Subleq | Take the branch after a zero result |
| Nybbleist | Compose bytes in high-nibble-first order |

The first release contains 96 Stage17 datums with 10 Encode targets
and 86 Apply targets. The native panel comprises 43 public workloads
and 13 held workloads. Twenty-four workloads distinguish the reference
interpreter from an executable substitution. The separate evaluation
export has 26 answer-free host and positional prompts.
[Native receipt](observed.json) · [Source manifest](source-manifest.json)

For each admitted guest, two isolated runs of the pinned upstream native
executor match the authorized fixture output. Separate isolated workers run
both host and shared-IR artifact forms. The stages compare complete selected
observations, including terminal status and exact output. A family needs
public and held positive witnesses and a matched host/IR substitution
that changes at least one observation. The Stage17 verifier must reject
the substituted output.

Brainfuck and Befunge retain independently sourced held programs and their
pinned reference-executor receipts. The other language panels split by
authored guest program inside the pinned upstream collection. The collector
excludes held programs present in the previous esoteric training receipt
and checks canonical guest disjointness. Each candidate workload retains
its native result or exclusion reason. Each artifact implements the
documented fragment and accepts guest programs separately.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 \
  nice -n 19 ionice -c3 .venv-tinker/bin/python \
  tools/polyglot_farm/breadth/encoder_campaign/build.py \
  --out runs/guest-encoder-campaign-batched
```

The cache uses locally available SHA-256-pinned source archives. Each
native batched invocation creates independent guest-machine state for
every workload. Batches run serially and leave a new sandbox work tree
empty. Held prompts and oracles are separate files. The collector makes
no remote sampling or training calls.

## Register and memory addendum

Subleq and Nybbleist add 12 locally rendered rows, including four complete
Encode targets. Each family has two public native fixtures and one held
fixture. All six workloads distinguish the executable substitution in both
artifact forms. Subleq exposes branch-on-zero through a self-modifying
integer memory program. The Nybbleist subset exposes byte assembly across
two four-bit register reads and writes.
[Native receipt](register-observed.json) · [Source manifest](register-source-manifest.json)

Replay with `--only subleq nybbleist --out runs/guest-encoder-campaign-registers`
to keep the five-family export intact.
