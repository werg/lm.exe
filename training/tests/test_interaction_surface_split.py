import json

from tinker_multilang.interaction_surface import split_coverage_failures, summarize


def observation(operation, payload):
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": operation,
                    "function": {"name": operation, "arguments": json.dumps(payload)},
                },
            ],
        },
        {"role": "tool", "name": operation, "tool_call_id": operation, "content": "{}"},
    ]


def test_split_coverage_uses_settled_calls_and_expands_dom_patches(tmp_path):
    messages = [
        *observation("event.recv", {}),
        *observation(
            "dom.commit",
            {"state": {"body": {"tag": "div"}, "aria": [{"role": "main"}]}},
        ),
        *observation(
            "dom.commit",
            {"patch": [{"path": ["body"], "value": {"tag": "div", "shadow": []}}]},
        ),
        *observation("worker.spawn", {"type": "SharedWorker"}),
    ]
    dataset = tmp_path / "rows.jsonl"
    dataset.write_text(
        "".join(
            json.dumps(
                {
                    "id": label,
                    "split": split,
                    "metadata": {"oss_repo": repo},
                    "messages": actions,
                }
            )
            + "\n"
            for label, split, repo, actions in (
                ("a", "train", "example/alpha", messages),
                ("b", "train", "example/alpha", messages),
                (
                    "c",
                    "eval",
                    "example/beta",
                    [*messages, *observation("net.sendBeacon", {})],
                ),
            )
        )
    )
    ledger = summarize([dataset])
    surfaces = ledger["split_coverage"]["browser_surfaces"]
    assert surfaces["dom_mutations"]["train"] == {"calls": 4, "rows": 2, "repos": 1}
    assert surfaces["shadow_dom"]["train"] == {"calls": 2, "rows": 2, "repos": 1}
    assert surfaces["shared_worker"]["eval"] == {"calls": 1, "rows": 1, "repos": 1}
    assert surfaces["send_beacon"]["train"] == {"calls": 0, "rows": 0, "repos": 0}
    assert (
        ledger["split_coverage"]["operations"]["net.sendBeacon"]["eval"]["calls"] == 1
    )
    assert (
        "browser_surfaces/shared_worker: 2 train calls across 1 repos"
        in split_coverage_failures(ledger)
    )
