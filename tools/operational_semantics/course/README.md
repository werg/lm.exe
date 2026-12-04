# Operational course exports

Run `python3 tools/operational_semantics/course/export.py` from the repository
root after the source qualification runs exist. The exporter writes five
datasets and an aggregate receipt under `runs/operational-course`. It
preserves the original task prompts, labels, splits and native verifier
settings, and records the source row and evidence digests. The original
datasets remain available for reproducing historical evaluations.

| File | Rows | Source and verification |
| --- | ---: | --- |
| `jq.jsonl` | 242 | jq 1.8 manual examples with recorded native results |
| `jq-dialects.jsonl` | 7 | jq 1.8 manual examples with recorded jq/gojq differences |
| `esoteric.jsonl` | 49 | Revision-pinned Esolang Wiki programs replayed in the pinned bangyen interpreters |
| `effectful.jsonl` | 2 | urllib3 MIT and SQLitedict Apache-2.0 tasks with effect, fixture and local reference artifact evidence |
| `performance.jsonl` | 3 | Paired performance variants of certified CLI tasks |

The pinned jq COPYING notice applies CC-BY-3.0 to the manual. The esoteric
rows distinguish the GPL-3.0 runtime from the Wiki's CC0-1.0 programs and
record each published revision permalink. SQLite operational tasks already
carry the full public-domain SQLite pin and source file digest at
`runs/operational-sqlite/train.jsonl`.

The performance task IDs use the `performance/` namespace and retain the
original ID in `native_task_id` and `task_id`. The native closure dataset
includes all six original Wave53 IDs. Two underlying performance task IDs
match native closures and one matches the original Wave53 cohort. The
performance variants share underlying programs and should count as additional
measurement tasks when computing program coverage.
