# Held API-default repair transfer

The one-step repair-trace fit matched the gated checkpoint on both held projects. The completion-only fit passed one project. At six turns the three arms made zero passing submissions, even though five of six attempts ended with passing trees. One additional action with the same total token budget converted all five passing trees into genuine passing submissions. [Native replay receipt](observed.json)

| Checkpoint | Passing trees at six turns | Passing submissions at six turns | Passing trees with one extra turn | Passing submissions with one extra turn |
| --- | ---: | ---: | ---: | ---: |
| Gated starting checkpoint | 2/2 | 0/2 | 2/2 | 2/2 |
| One-step repair trace | 2/2 | 0/2 | 2/2 | 2/2 |
| One-step completion projection | 1/2 | 0/2 | 1/2 | 1/2 |

Four of the five passing trees got their first successful public retest on turn six. The repair-trace `has-flag` attempt passed public testing on turn five, then used `context.handover` before submitting on turn seven. The completion-only `comma-separated-tokens` attempt still failed the public caller after the extra turn. The continuation preserved every original prompt, action, tool observation and the total token budget.

Both fit clients started at the gated checkpoint. Their first training-state restore requests timed out before optimization. Both restores succeeded on retry, and each arm saved a sampler after one optimizer step. This single-seed, two-repository development pilot detected no gain over the gated checkpoint and does not justify promoting either pilot checkpoint.

The panel reserves two independent repositories. The supplied Python caller imports the editable port and invokes its API directly. `has-flag` tests the omitted argument against real process arguments from its upstream README, then checks the other documented calls and eleven original test calls. `comma-separated-tokens` tests omitted input to `parse` and conceals ten further upstream parse and stringify calls. Both native suites and reference callers run twice. Their observed exits, stderr, semantic JSON values and fixture-world digests define the grading contract. The original fixtures and README examples used for concealed cases stay outside the model checkout. [has-flag upstream](https://github.com/sindresorhus/has-flag/tree/0b718d4ddc93676df1fd79c26161a8a158ed0330) · [comma-separated-tokens upstream](https://github.com/wooorm/comma-separated-tokens/tree/1c089f821008a95b4c001b5c288fa705506ea784)

Two qualified repair demonstrations use the same initial prompts and starting trees across both arms. The repair arm sees the public check, localized edits, retests and submission. The completion arm receives the original localized edits together as its final answer. Each completion projection runs the full native-derived grader and reconstructs the exact artifact from its corresponding repair. Both arms use one optimizer step at a learning rate of `1.5e-5`, two examples and the same 1,024 supervised-token cap. Example-weight normalization gives each arm total supervised weight 512. The rendered repair and completion inputs contain 564 and 247 supervised tokens respectively. The training input is the authored-only export. [Training collector and native qualification](../api_repair/README.md)

Each measured attempt uses six turns and generates up to 2,600 tokens in total, with a cap of 1,750 per response. The protocol uses the same seed schedule, model, public feedback and initial files across all checkpoints. Qualification includes a real final submission that passes the independent caller and the concealed fixture batches. The final-tree diagnostic runs the same grader on whatever tree remains when the attempt ends.

Replay the visible model actions, verify their prompt digests, rebuild final workspaces and rerun their native gates from the repository root. The first run fetches missing pinned upstream trees. The offline tokenizer cache must already exist.

```bash
PYTHONPATH=training HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-tinker/bin/python \
  tools/transform_curriculum/shell_teacher/diagnostics/fresh_writing_transfer/pilot.py
```

To reconstruct the fit inputs locally, first run `../api_repair/default_repair.py --authored-only --out runs/api-default-repair-authored` using its repository-relative path. Then run `fit.py repair --dry-run --out runs/fresh-held-writer/repair-preview` and `fit.py completion --dry-run --out runs/fresh-held-writer/completion-preview` from the repository root using the same Python environment. Compare the resulting fit protocols against the `fit_protocols` fields in the pilot receipt.
