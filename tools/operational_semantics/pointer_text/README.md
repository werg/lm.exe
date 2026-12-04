# Local pointer execution and whole interpreter encoding

Twenty distinct read-only JSON Pointer queries come from successful assertions in two pinned JSON Patch conformance files. Each uses the original document and an upstream expected value. Independent json-c and Python jsonpointer execution agrees on all 20. The development panel includes array access, empty property names, literal punctuation, and the escape-order distinction for `#/~01`. [Native receipt](native.json) · [Upstream notice](dev/upstream-notice.md)

A pointer interpreter sampled in an earlier experiment and lowered to the shared IR passed all 20 in isolated execution. Reversing its two escape-decoding instructions caused exactly the upstream escape-order case to fail. The attached artifact and case data replay locally with `PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/pointer_text/replay.py`. [Execution receipt](dev/replay.json)

A separate compact-text encoding experiment asked the gated model to write the complete interpreter directly from operational rules, three public Slack API observations and the shared instruction ABI. The first generation and two public feedback retries exhausted 1,536 tokens each. No artifact from this experiment passed public qualification. [Encoding receipt](encoding.json)
