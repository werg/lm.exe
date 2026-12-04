import json

import pytest

from record import save
from sample_shell import shell_action, visible_feedback
from turn_extension import bind_protocol


def test_native_bash_argument_envelope_preserves_literal_script():
    script = "cat > /work/main <<'EOF'\nfirst\nsecond\nEOF\n"
    assert shell_action(json.dumps({"raw": script})) == {"shell": script}
    assert shell_action(json.dumps({"name": "bash", "arguments": {"raw": script}})) == {"shell": script}
    assert shell_action(json.dumps({"raw": script}) + "}") == {"shell": script}
    assert shell_action(json.dumps({"raw": script}) + ";echo second") is None
    assert shell_action('{"raw":"incomplete') is None
    assert shell_action(json.dumps({"name": "other", "arguments": {"raw": script}})) is None
    assert shell_action(json.dumps({"raw": script, "unrecognized": 1})) is None


def test_only_completed_turn_cap_preserves_spend_and_archived_feedback(tmp_path):
    protocol = {"task": "fixture", "turns": 1, "tokens": 7, "guide_sha256": "guide"}
    assert not bind_protocol(tmp_path, protocol, allow=False)
    save(tmp_path / "teacher-result.json", {**protocol, "tokens_used": 3, "actions": [{}], "submitted": False})
    save(tmp_path / "model-00.private.json", {"tokens": 3})
    save(tmp_path / "action-00.json", {"kind": "invalid"})
    new = {**protocol, "turns": 4}
    for incompatible in ({**new, "tokens": 8}, {**new, "guide_sha256": "other"}):
        with pytest.raises(ValueError):
            bind_protocol(tmp_path, incompatible, allow=True)
    with pytest.raises(ValueError):
        bind_protocol(tmp_path, new, allow=False)
    boundary = bind_protocol(tmp_path, new, allow=True)
    assert set(boundary) == {1} and "4 generated tokens left" in boundary[1]
    assert bind_protocol(tmp_path, new, allow=False) == boundary
    assert json.loads((tmp_path / "result-at-1-turns.json").read_bytes())["tokens_used"] == 3

def test_reloading_a_shell_receipt_preserves_prompt_bytes():
    feedback = {"exit": 1, "stdout": "partial", "stderr": "warning"}
    before = json.dumps(feedback, ensure_ascii=False)
    archived = json.loads(json.dumps({"feedback": feedback, "kind": "shell"}, sort_keys=True))
    assert visible_feedback(archived) == before
    reply = {"feedback": feedback, "kind": "shell", "visible_feedback": before}
    assert visible_feedback(json.loads(json.dumps(reply, sort_keys=True))) == before


def test_only_a_per_turn_truncation_with_budget_left_can_retry():
    from sample_shell import chunk_feedback

    assert chunk_feedback(None, 8000, 0) is None
    assert chunk_feedback(1500, 700, 0) is None
    assert chunk_feedback(1500, 650, 200) is None
    feedback = chunk_feedback(1500, 1500, 3000)
    assert feedback["remaining_generated_tokens"] == 3000


def test_unreconciled_remote_call_keeps_other_task_receipts(tmp_path, monkeypatch):
    import sys
    import sampled_results

    selection = [{"task": name, "key": name} for name in ("interrupted", "completed")]
    save(tmp_path / "manifest.json", {"selection": selection})
    for job in selection:
        session = tmp_path / "sessions" / job["key"]
        session.mkdir(parents=True)
        protocol = {"task": job["task"], "checkpoint": "base", "guide_sha256": "guide",
                    "row_sha256": "row", "turns": 2, "tokens": 4}
        sample = {"prompt_sha256": "prompt", "prompt_tokens": 12, "tokens": 2, "cap": 4, "stop_reason": "stop"}
        turn = {"prompt_sha256": "prompt", "tokens": 2, "stop": "stop"}
        save(session / "teacher-protocol.json", protocol)
        save(session / "teacher-result.json", {**protocol, "tokens_used": 2, "actions": [turn],
                                              "submitted": False, "passed": False})
        save(session / "model-00.private.json", sample)
        save(session / "state.json", {"events": []})
    save(tmp_path / "sessions/interrupted/model-01.issued.json",
         {"prompt_sha256": "unreturned", "reserved_tokens": 2})
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["audit", "--campaign", str(tmp_path), "--out", str(out)])
    with pytest.raises(SystemExit, match="unreconciled generation"):
        sampled_results.main()
    report = sampled_results.read(out / "report.json")
    assert set(report["unreconciled_tasks"]) == {"interrupted"}
    assert [r["task"] for r in report["tasks_observed"]] == ["completed"]
    assert report["calls"] == 1 and report["generated"] == 2
    assert report["prompt_tokens"] == report["largest_prompt_tokens"] == 12
    assert not (out / "registry.json").exists()
