"""Score raw model answers for the matched native Apply panel."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath

from tinker_multimodal.filesystem_apply import verify_filesystem_delta
from tinker_multimodal.semantic_json import parse, verify_neural_apply


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def view(row):
    return row.get('apply_view', 'complete')


def target(row):
    return row['messages'][-1]['content']


def verified_observation(row):
    verifier = row['verifier']
    if verifier['kind'] == 'neural_filesystem_delta':
        return {**json.loads(verifier['expected_fields']), 'world': verifier['final_tree']}
    return json.loads(verifier['expected_json'])


def grade(row, prediction):
    verify = verify_filesystem_delta if row['verifier']['kind'] == 'neural_filesystem_delta' else verify_neural_apply
    return verify(row, prediction)['passed']


def fixture_world(fixture):
    files = fixture.get('files', {})
    directory = {'kind': 'directory', 'mode': '0775'}
    world = {path: directory for path in fixture.get('directories', [])}
    world.update({path: {'kind': 'file', 'mode': '0664', 'content': body} for path, body in files.items()})
    for path in tuple(world):
        for parent in PurePosixPath(path).parents:
            if parent.parts:
                world.setdefault(parent.as_posix(), directory)
    return world


def relation(rows):
    answers = [verified_observation(row) for row in rows]
    if answers[0] == answers[1]:
        return 'agreement'
    if any((answer['exit'], answer['exception']) != (answers[0]['exit'], answers[0]['exception'])
           for answer in answers[1:]):
        return 'status_divergence'
    both_success = all(answer['exit'] == 0 for answer in answers)
    world_difference = answers[0].get('world') != answers[1].get('world')
    if both_success:
        return 'success_world_divergence' if world_difference else 'success_stream_divergence'
    return 'failure_observation_divergence'


def success_baseline(row):
    answer = {'exit': 0, 'exception': None}
    if view(row) == 'filesystem_delta':
        answer['changes'] = {}
    elif view(row) == 'complete':
        initial = row.get('initial_world')
        if initial is None:
            initial = fixture_world(json.loads(row['messages'][0]['content'].rsplit('\n\nFixture\n', 1)[1]))
        answer.update(stdout='', stderr='', world=initial)
    return json.dumps(answer)


def summarize(rows, predictions=None):
    pairs = defaultdict(list)
    known = set()
    for row in rows:
        if row['id'] in known:
            raise ValueError(f"duplicate row: {row['id']}")
        known.add(row['id'])
        pairs[row['pair_id'], view(row)].append(row)
    if predictions is not None and set(predictions) - known:
        raise ValueError(f'unrecognized predictions: {sorted(set(predictions) - known)[:5]}')

    groups = defaultdict(list)
    per_row, per_pair = {}, []
    for (pair_id, apply_view), pair in sorted(pairs.items()):
        if len(pair) != 2 or {row['artifact_role'] for row in pair} != {'faulty', 'corrected'}:
            raise ValueError(f'incomplete pair: {pair_id}/{apply_view}')
        first, second = pair
        if len({(row['oss_repo'], row['split'], row['fixture']['input_sha256']) for row in pair}) != 1:
            raise ValueError(f'unmatched pair: {pair_id}/{apply_view}')
        # The stored full relation remains fixed across views. Agreement here can be masked by a narrower view.
        observed = first.get('outcome_relation')
        observed = relation(pair) if observed is None or observed == 'disagreement' else observed
        results = []
        for row, other in ((first, second), (second, first)):
            scores = {
                'success_unchanged': grade(row, success_baseline(row)),
                'paired_answer_swap': grade(row, target(other)),
            }
            if predictions is not None:
                prediction = predictions.get(row['id'])
                scores['model'] = prediction is not None and grade(row, prediction)
            per_row[row['id']] = scores
            results.append(scores)
        per_pair.append({'pair_id': pair_id, 'view': apply_view, 'rows': [first['id'], second['id']],
                         'both_members_correct': {key: results[0][key] and results[1][key] for key in results[0]}})
        for group in ('all', f"split/{first['split']}", f"repository/{first['oss_repo']}",
                      f'view/{apply_view}', f'full_relation/{observed}',
                      f'view_relation/{relation(pair)}', f'view/{apply_view}/full_relation/{observed}'):
            groups[group].append(results)
    metrics = {}
    for group, grouped in sorted(groups.items()):
        by_baseline = {}
        for key in grouped[0][0]:
            correct_rows = sum(left[key] + right[key] for left, right in grouped)
            both_correct = sum(left[key] and right[key] for left, right in grouped)
            by_baseline[key] = {
                'correct_rows': correct_rows, 'rows': len(grouped) * 2,
                'row_accuracy': correct_rows / (len(grouped) * 2),
                'both_members_correct': both_correct, 'pairs': len(grouped),
                'pair_accuracy': both_correct / len(grouped),
            }
        metrics[group] = by_baseline
    return {'groups': metrics, 'per_row': per_row, 'per_pair': per_pair,
            'missing_predictions': None if predictions is None else len(known - predictions.keys())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rows', type=Path, nargs='+')
    parser.add_argument('--predictions', type=Path, help='JSONL objects with id and raw prediction string')
    args = parser.parse_args()
    predictions = None
    if args.predictions:
        predictions = {}
        for raw in args.predictions.read_bytes().splitlines():
            if not raw.strip():
                continue
            line = parse(raw)
            if not isinstance(line, dict) or set(line) != {'id', 'prediction'} or not all(isinstance(value, str) for value in line.values()):
                raise ValueError('each model output must have an id and a prediction string')
            if line['id'] in predictions:
                raise ValueError(f"duplicate prediction: {line['id']}")
            predictions[line['id']] = line['prediction']
    print(json.dumps(summarize([row for path in args.rows for row in read_jsonl(path)], predictions), indent=2))


if __name__ == '__main__':
    main()
