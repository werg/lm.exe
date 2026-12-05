# Native C-Mix/II specialization

C-Mix/II 2.0.12 generates an interpreter-specific compiler from its published C-subset interpreter `examples/cint/answr2.c` and the upstream `answr2.cmx` binding declaration. That generated executable accepts guest source and emits a C residual. It compiles the original `power.c` and `gcd.c` in separate Bubblewrap workers. Each residual runs in its own worker with two dynamic integer arguments and the upstream scalar runtime functions. The original guest, interpreter, compiler and C-Mix executable are absent from this residual world.

Each generated residual reproduces byte for byte after recompilation and matches eight native interpreter observations and the independent arithmetic oracle. The genuine GCD residual disagrees with all eight power results. C-Mix uses direct construction of a generating extension. The evidence qualifies F1 and a reusable guest compiler under that construction. The C-Mix run establishes no self-application. [Execution receipt](observed.json)

The local compatibility changes add legacy C++ standard-library include adapters and friend declarations for current GCC, initialize the missing memo table entry to the existing no-pointer-following function, and correct the upstream parser's name allocation. The guest programs and interpreter definition come from the original C-Mix distribution. The local compatibility changes have not been communicated to the C-Mix development team. [Source distribution](https://www.ibiblio.org/pub/linux/devel/lang/c/) · [C-Mix license](COPYING.cmix)

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cmix/replay.py
```

The runner verifies both archive digests. It needs GCC, GNU Make, Bubblewrap, Flex and Bison. The last two default to the Nix tool paths used for this receipt and can be set with `--flex` and `--bison`. Generated sources and the execution receipt are written to `runs/futamura-cmix`.

## Stage17 course

The course supplies one F1 repository task for `power.c`, its verified teacher trajectory, and one held F1 repository task for `gcd.c`. The public input for each is the exact pair authored in the upstream example Makefile. The other seven pairs per guest exercise independently checked integer results. Both submitted residuals build in the production repository verifier and pass all eight cases with exact stdout, empty stderr, successful exit and unchanged filesystem. The model-facing source and starter files retain the original upstream C-Mix sources and notice. The standalone residual links only the required runtime functions. The C-Mix license permits redistribution of unmodified sources and disclaims rights in generated output except any rights already held in the input data.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/cmix/course.py
```
