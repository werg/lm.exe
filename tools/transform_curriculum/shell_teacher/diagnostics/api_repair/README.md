# Native API-default repair demonstrations

Two train repositories supply original JavaScript API calls and native reference observations. `normalize-path` keeps a trailing separator only for explicit boolean `false`. Its starter mistakenly preserves the separator for explicit `null`, `0`, and the empty string. `indent-string` distinguishes omitted parameters from explicit `null`. Its starter conflates the two for both `count` and `options`. Two successive public failures identify those defects independently.

The collector fetches each pinned Git tree and runs its original assertions twice under Node. It forwards calls to the original implementation, records semantic return values or exception classes and messages, and adds a few argument-presence controls using inputs from the original tests. The `normalize-path` tests use Node's built-in synchronous test interface in place of Mocha and disable the optional benchmark override. Generated Python consumers import each port directly and check all arguments, including omitted trailing positions. The verifier compares JSON semantically and checks exit status, stderr and the final filesystem. It covers three public and 37 concealed calls for `normalize-path` and four public and 50 concealed calls for `indent-string`.

The supervised actions come from authored, localized repairs and recorded native tool responses. Each episode starts from the included faulty translation, ends in a successful submission, and verifies that the submitted artifact is the same tree that passed the last public run. Each row passes the SFT loss-mask and likelihood-OPSD action checks. From the repository root, rebuild the authored demonstrations, registry, notices, and private native fixture rows with Node 22 and the existing tokenizer cache.

```bash
PYTHONPATH=training HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-tinker/bin/python \
  tools/transform_curriculum/shell_teacher/diagnostics/api_repair/default_repair.py
```

The outputs are under `runs/api-default-repair`. The initial Git fetch requires network access. The teacher replay itself needs no model calls. [normalize-path source and tests](https://github.com/jonschlinkert/normalize-path/tree/52c3a95ebebc2d98c1ad7606cbafa7e658656899) · [indent-string source and tests](https://github.com/sindresorhus/indent-string/tree/4d37be9198352c1ff458e377d60a88797f0cd666)
