#!/usr/bin/env python3
"""Score native executor responses by observation field and by matched pair."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tools/transform_curriculum/shell_teacher/diagnostics/faulty_apply'))

from score import grade, read_jsonl, success_baseline, target, verified_observation
from tinker_multimodal.apply_world import apply_delta
from tinker_multimodal.semantic_json import parse, typed


def score_fields(row, prediction):
    wanted = typed(parse(target(row).encode()))
    named_fields = dict(wanted[1])
    if 'changes' in named_fields:
        named_fields['world'] = typed(row['verifier']['final_tree'])
    submitted, reconstructed = {}, None
    if isinstance(prediction, str):
        try:
            value = parse(prediction.encode())
            if isinstance(value, dict):
                submitted = {key: typed(field) for key, field in value.items()}
                if isinstance(value.get('changes'), dict) and 'world' in named_fields:
                    reconstructed = typed(apply_delta(row['initial_world'], value['changes']))
        except (ValueError, UnicodeError, RecursionError):
            pass
    scores = {
        key: (reconstructed if key == 'world' and 'changes' in named_fields else submitted.get(key)) == field
        for key, field in named_fields.items()
    }
    scores['strict'] = isinstance(prediction, str) and grade(row, prediction)
    return scores


def measures(records, field):
    applicable = [pair for pair in records if all(field in member for member in pair)]
    if not applicable:
        return None
    n = len(applicable)
    correct = sum(left[field] + right[field] for left, right in applicable)
    both = sum(left[field] and right[field] for left, right in applicable)
    return {'correct_rows': correct, 'rows': 2 * n, 'row_accuracy': correct / (2 * n),
            'both_members_correct': both, 'pairs': n, 'pair_accuracy': both / n}


def summarize_fields(rows, raw_predictions, strict_predictions=None):
    if strict_predictions is None:
        strict_predictions = raw_predictions
    grouped, pairs, details = defaultdict(list), [], {}
    expected_ids = {row['id'] for row in rows}
    if len(expected_ids) != len(rows):
        raise ValueError('duplicate task IDs')
    if (set(raw_predictions) | set(strict_predictions)) - expected_ids:
        raise ValueError('unknown predictions')
    matches = defaultdict(dict)
    for row in rows:
        key = (row['pair_id'], row['apply_view'])
        role = row['artifact_role']
        if role in matches[key]:
            raise ValueError(f'{key}: repeated revision role')
        matches[key][role] = row
    for (pair_id, view), pair in sorted(matches.items()):
        if set(pair) != {'faulty', 'corrected'}:
            raise ValueError(f'{pair_id}/{view}: missing revision mate')
        first, second = pair['faulty'], pair['corrected']
        if len({(row['oss_repo'], row['split'], row['fixture']['input_sha256']) for row in pair.values()}) != 1:
            raise ValueError(f'{pair_id}/{view}: unmatched repository or invocation')
        one, two = verified_observation(first), verified_observation(second)
        labels = ['all', f'view/{view}', f"repository/{first['oss_repo']}", f"relation/{first['outcome_relation']}"]
        if one['exit'] == two['exit'] != 0 and (one['exception'] is None) != (two['exception'] is None):
            labels.append('same_exit_caught_uncaught')
        if 'world' in one:
            if not one['world'] and not two['world']:
                labels.append('both_final_worlds_empty')
            elif one['world'] == first['initial_world'] and two['world'] == second['initial_world']:
                labels.append('both_final_worlds_unchanged')
            if one['world'] != two['world']:
                labels.append('world_differs_by_revision')
            if any(answer['exit'] != 0 and answer['world'] != row['initial_world']
                   for answer, row in ((one, first), (two, second))):
                labels.append('failure_leaves_written_state')
        scores = []
        for row, other in ((first, second), (second, first)):
            key = row['id']
            raw = score_fields(row, raw_predictions.get(key))
            eligible = score_fields(row, strict_predictions.get(key))
            results = {
                'raw': raw, 'strict': eligible,
                'success_unchanged': score_fields(row, success_baseline(row)),
                'paired_answer_swap': score_fields(row, target(other)),
            }
            details[key] = results
            scores.append(results)
        left, right = scores
        pairs.append({'pair_id': pair_id, 'view': view, 'groups': labels, 'row_ids': [first['id'], second['id']],
                      'both_members_correct': {method: {field: value and right[method][field]
                                                        for field, value in fields.items()}
                                               for method, fields in left.items()}})
        for label in labels:
            grouped[label].append((left, right))
    groups = {}
    for label, items in sorted(grouped.items()):
        groups[label] = {}
        for method in ('raw', 'strict', 'success_unchanged', 'paired_answer_swap'):
            outcomes = [(left[method], right[method]) for left, right in items]
            fields = sorted({field for pair in outcomes for member in pair for field in member})
            groups[label][method] = {field: measures(outcomes, field) for field in fields}
    return {
        'groups': groups,
        'per_row': details, 'per_pair': pairs,
        'missing_raw_predictions': len(expected_ids - raw_predictions.keys()),
        'missing_strict_predictions': len(expected_ids - strict_predictions.keys()),
    }


def predictions(path):
    if path is None:
        return {}
    result = {}
    for row in read_jsonl(path):
        identifier = row['id']
        if identifier in result or not isinstance(row['prediction'], str):
            raise ValueError(f'{identifier}: expected one raw prediction string')
        result[identifier] = row['prediction']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rows', type=Path)
    parser.add_argument('--raw-predictions', type=Path)
    parser.add_argument('--strict-predictions', type=Path)
    parser.add_argument('--view', choices=('status', 'filesystem_delta', 'complete'))
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.rows) if not args.view or row['apply_view'] == args.view]
    raw = predictions(args.raw_predictions)
    eligible = predictions(args.strict_predictions) if args.strict_predictions else None
    report = summarize_fields(rows, raw, eligible)
    report['panel_sha256'] = hashlib.sha256(args.rows.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
