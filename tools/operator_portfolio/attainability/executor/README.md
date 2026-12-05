# Native executor revision pairs

The train shard contains 66 rows from 11 matched invocations of direct upstream parent and fix commits. The held panel contains 42 rows from seven invocations in separate repositories. Each revision of each invocation has a status view, a sparse filesystem delta view and a full observation. The warm-up uses the full observation of the same invocation as the anchor.

| Split | Upstream | Behavior exercised |
| --- | --- | --- |
| Train | `isaacs/node-mkdirp` | Native mkdir calls preserve or replace a blocking file, create relative directories and leave existing content unchanged. |
| Train | `pappasam/toml-sort` | Exit 1 with a caught error or an uncaught exception, empty and unchanged worlds, and an in-place batch that leaves exactly the first file rewritten after failure. |
| Held | `myint/unify` | Exit status for a missing input, preservation of an empty file, and a rewrite alongside a missing input. |
| Held | `asottile/add-trailing-comma` | A real dash-named input versus stdin, same exit with and without an uncaught exception, and a failing batch that rewrites only the first file. |

Each observation comes from two independent sandbox runs. Source and pinned dependencies are read-only under `/target`. The mutable tree starts clean under `/world` and is captured after process exit. The exporter checks native answers, swapped revision answers and malformed responses using the trainer verifier. The full view includes exact streams and all remaining nodes, including unchanged inputs. In TOML cases the prompt describes the parser as a dependency and full stderr can include frames from that dependency.

Use the repository's existing native CLI sandbox and Tinker renderer environment to regenerate the corpus. The package pins the two train roots and the TOML dependency, including the upstream license per revision. The held runtime for unify is the same Nix Python 3.12 closure used by the earlier CLI Apply collector, since that revision imports `lib2to3`. The other Python invocations use `/usr/bin/python3`. Exact stream hashes depend on the runtime versions in the producer receipt.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/operator_portfolio/attainability/executor/revisions.py
```

The train shard SHA-256 is `6c5e02b9c32dfe11d2a8067a9112a76729e0521ce4a7e682b4d951e8c49947dc`. The held shard SHA-256 is `1e2b0b711a741dccfd81ba80b576f44dcd50e41fa590e8f111dec75d364be382`. The exporter writes the train registry and a train-only receipt alongside the shards.

```sh
PYTHONPATH=training python3 tools/operator_portfolio/attainability/executor/field_metrics.py \
  runs/executor-revision-pairs/held.jsonl --view complete \
  --raw-predictions raw.jsonl --strict-predictions complete.jsonl
```

Prediction files contain JSONL objects with `id` and a `prediction` string. The raw report grades the entire supplied answer string. The strict report also treats a response as absent when the caller excludes it for a sampling or protocol failure. Both reports show exact JSON verifier scores and individual observation fields, including reconstructed final world for delta answers. Every metric reports row accuracy and the fraction of pairs with both revision answers correct. The CLI also reports the success-with-unchanged-world and swapped-answer baselines.

## Visible reply diagnostics

`observation_diagnostics.diagnose_full_observation` inspects a visible reply, the native gold JSON, the read-only implementation paths and the mutable input paths. It uses the same typed JSON comparison as the full observation verifier for the single-brace counterfactual. It never substitutes the counterfactual for the sampled reply. An incomplete world can establish only the read-only keys that are visibly present, even when the last key's value is truncated.

The four original capture hashes reproduce one valid JSON reply, one exact single-brace match on the faulty `docformatter` response, and two truncated `pyjson5` replies that already include read-only implementation files. [Observed replies](observation-diagnostics-observed.json)
