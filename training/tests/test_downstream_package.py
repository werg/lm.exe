import json
from tinker_multimodal.downstream_package import composed_reward, verify_downstream


def test_native_calls_and_final_world():
    files = [{"path":"a","text":"1","mode":420,"type":"file"},{"path":"b","text":"2","mode":416,"type":"file"}]
    expected = {"calls":[{"return":3},{"return":True}],"world":files,"root_mode":448}
    row = {"verifier":{"expected_json":json.dumps(expected)}}
    assert verify_downstream(row,json.dumps({**expected,"world":files[::-1]}))["passed"]
    for change in ({"calls":expected["calls"][::-1]}, {"world":files[:1]}, {"world":[files[0],files[0]]},
                   {"root_mode":True}, {"calls":[{"return":3},{"return":1}]}):
        assert not verify_downstream(row,json.dumps({**expected,**change}))["passed"]
    wrong = {**expected,"world":[]}
    # The executor guessed native behavior from the input despite receiving incorrect IR.
    assert composed_reward(expected,wrong,json.dumps(expected))["score"]==0
    assert composed_reward(expected,expected,json.dumps(wrong))["score"]==0
    assert composed_reward(expected,expected,json.dumps(expected))["score"]==1
