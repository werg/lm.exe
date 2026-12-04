import json

import pytest

from replay import batches


def test_bounded_edits_restore_exact_text_and_keep_mode():
    text = "body line one\n\n" * 60 + "last line without newline"
    edit = {"file": "dst://main.c", "content": text, "file_mode": 0o640}

    def fits(operations):
        return len(json.dumps(operations)) <= 210

    groups = list(batches([edit], fits))
    assert len(groups) > 1
    assert all(fits(batch) for batch in groups)
    first, *rest = [operation for batch in groups for operation in batch]
    assert first["file_mode"] == edit["file_mode"]
    restored = first["content"]
    for change in rest:
        assert restored.count(change["old"]) == 1
        restored = restored.replace(change["old"], change["new"], 1)
    assert restored == text


def test_oversized_nontext_operation_fails_closed():
    with pytest.raises(ValueError, match="oversized non-text operation"):
        list(batches([{"file": "dst://archive", "content_base64": "AAAA"}], lambda _: False))
