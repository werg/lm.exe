"""Partial native results must never replace a previously verified training release."""
import json

import pytest

from collect import publish_results


@pytest.mark.parametrize("consumers,routes", [
    ({"project": {"error": "native timeout"}}, {}),
    ({"project": {"sampled_queries": 32}}, {"held/whole": "runner timeout"}),
])
def test_failed_retry_keeps_previous_release(tmp_path, consumers, routes):
    accepted = {"train": b"verified training bytes", "dev": b"verified held bytes"}
    publish_results(tmp_path, accepted, {"consumers": {}, "route_errors": {}})
    receipt = (tmp_path / "observed.json").read_bytes()
    attempt = {"consumers": consumers, "route_errors": routes}
    with pytest.raises(ValueError, match="Incomplete collection"):
        publish_results(tmp_path, {"train": b"partial"}, attempt)
    for name, data in accepted.items():
        assert (tmp_path / (name + ".jsonl")).read_bytes() == data
    assert (tmp_path / "observed.json").read_bytes() == receipt
    assert json.loads((tmp_path / "last-failed-attempt.json").read_bytes()) == attempt
