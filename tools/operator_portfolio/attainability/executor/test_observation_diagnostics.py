import json

from attainability.executor.observation_diagnostics import diagnose_full_observation


def test_exact_single_brace_uses_native_types_and_ignores_mapping_order():
    gold = '{"exit":0,"world":{}}'
    flags = diagnose_full_observation('{"world":{},"exit":0', gold_json=gold, implementation_paths=[])
    assert flags['json_parsed'] is False
    assert flags['one_missing_closing_brace_matches_native'] is True
    for malformed in ('{"world":{', '{"world":{},"exit":false', '{"world":{},"exit":0,"exit":0'):
        assert not diagnose_full_observation(malformed, gold_json=gold, implementation_paths=[])[
            'one_missing_closing_brace_matches_native'
        ]


def test_partial_world_reports_only_direct_visible_keys():
    body = json.dumps({'stdout': '"world":{"lib/wrong.py":{}}'})[:-1]
    truncated = body + ',"world":{"other":{"lib/wrong.py":"nested"},"lib/code.py":{"content":"partial'
    options = dict(gold_json='{"world":{}}', implementation_paths=['lib/code.py', 'lib/wrong.py'])
    assert diagnose_full_observation(truncated, **options)['readonly_world_paths'] == ['lib/code.py']
    unobservable = diagnose_full_observation(body + ',"world":{"lib/code.py', **options)
    assert unobservable['world_visibility'] == 'unknown'
    assert unobservable['readonly_world_paths'] is None


def test_full_observation_excludes_paths_also_in_mutable_world():
    visible = '{"world":{"shared":{},"expected.py":{},"source":{},"source/main.py":{}}}'
    result = diagnose_full_observation(visible, gold_json='{"world":{"expected.py":{}}}',
                                       implementation_paths=['shared/main.py', 'expected.py', 'source/main.py'],
                                       initial_paths=['shared/input.txt'])
    assert result['json_parsed'] is True
    assert result['world_visibility'] == 'complete'
    assert result['readonly_world_paths'] == ['source', 'source/main.py']
