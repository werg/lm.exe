# Paged Apply warmup on large training packages

Each example is a decision in the same paged executor used by Stage17 and the held Round 1 benchmark. The deterministic teacher sees the module names actually invoked during one public call. The student sees the package interface, the initial world, and its own accumulated file observations. The VM's function and branch trace is available only in the privileged OPSD context.

Thirty-five public upstream assertions supply 376 supervised decisions across date-fns and Remeda. Every function has been run separately in native Node and in the full shared IR package. The teacher searches the real index and reads the modules supplying the invoked functions. It follows actual byte cursors to read continued pages. For date-fns it looks up the requested export getter and its matching import binding in the 85 KB package entry. Following those two spans avoids reading unrelated getters. Every other invoked module must reconstruct byte for byte from the reader's actual responses before the teacher can submit. The final target is the complete native observation, including the filesystem. All 35 episodes finished with no case excluded.

The renderer measured at most 16,054 input tokens per decision. The course balances search, read and submit steps. The 160-row sample includes all 35 final submissions. Ramda and all other Round 1 development roots remain outside this training pool. [Verified actions and upstream fixtures](observed.json) · [Qualified source packages](../../../universal_ir/large_train/README.md)

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/paged_warmup/collect.py
```
