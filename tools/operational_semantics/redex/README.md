# R6RS execution from operational rules

The learner receives the complete upstream Redex definition of Scheme's R6RS reduction relation and a guest expression from the same project's conformance suite. It predicts the enabled initial rules and **all** permitted terminal value sequences. This task supplies an operational specification, handles internally mutable programs, and gives privileged teachers actual named reduction steps. The student input contains the model and expression. It omits the test harness, expected answers and trace. [Pinned model, fixture files and runtime packages](pin.json)

Among 333 upstream cases, 134 distinct expressions from 11 suites qualified. Each began with an empty abstract store and ended with scalar booleans or exact integers, including multiple-value returns. The collector exhaustively followed Redex's relation, normalized complete terminal stores with the upstream harness, and compared the resulting set to the author's assertions. It independently ran the guest using Racket's implementation of R6RS and checked that its result belonged to the allowed set. Both observations and the first twelve steps on a deterministically selected path had to repeat in a fresh offline process. The certified traces exercised 51 named rules. Six expressions had multiple legal answers. Reporting only the concrete runtime's answer failed all six. This is one upstream project, used for training only. [Native and grading controls](observed.json)

The profile includes procedure application, dynamic-wind, non-local exits, multiple values, mutable pairs and exception handling. The grader treats both outer sets as unordered while preserving tuple order and the types of their elements. The reference SFT answers use a stable sorted representation. The release includes the original MIT terms and dual-license declaration. [Upstream source](https://github.com/racket/redex/tree/2a68aa08326830d8f4ff8949b097c69c33288f44/redex-examples/redex/examples/r6rs) · [License](LICENSE) · [MIT terms](LICENSE-MIT.txt)

Reproduce from the repository root on x86-64 Ubuntu with the two package files identified in the pin and Bubblewrap. The collector accepts a different download directory via `--runtime`. Case receipts can resume after interruption. A repeated run keeps the registered data under `runs/r6rs-operational`.

```bash
mkdir -p runs/redex-runtime
(cd runs/redex-runtime && apt-get download racket=8.18+dfsg1-1ubuntu1 racket-common=8.18+dfsg1-1ubuntu1)
for deb in runs/redex-runtime/*.deb; do dpkg-deb -x "$deb" runs/redex-runtime/root; done
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/redex/collect.py
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/redex/verify.py
```
