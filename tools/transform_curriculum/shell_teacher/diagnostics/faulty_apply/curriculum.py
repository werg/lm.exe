"""Export paired CLI Apply observations at three levels, with repository-held evaluation."""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import subprocess
from pathlib import Path

from tinker_multimodal.apply_world import world_delta

from collect import (ARCHIVE, ARCHIVE_SHA256, ARTIFACTS, MODEL, NORMALIZATION, ROOT,
                     canonical, execute_pair, read_pin, row_for, sha, write)
from score import fixture_world, summarize, verified_observation
from upstream import PROJECTS, collect_projects, environment

INVENTORY = 'faulty-native-apply-curriculum'
PREFIX = 'faulty-apply-curriculum/'
VIEWS = {
    'status': 'Return one JSON object with exit (integer) and exception (uncaught runtime exception class or null).',
    'filesystem_delta': (
        'Return one JSON object with exit (integer), exception (uncaught runtime exception class or null), '
        'and changes (object keyed by changed relative path). For each added or modified file use '
        '{kind, mode, content}, for each added or modified directory use {kind, mode}, and for each removed '
        'path use null. Include every changed path once, including descendants removed with a directory. '
        'Omit paths whose nodes are unchanged. Set kind to file or directory. ' + NORMALIZATION
    ),
    'complete': (
        'Return one JSON object with exit (integer), exception (uncaught runtime exception class or null), '
        'stdout and stderr (strings), and world (object keyed by relative path). Include every file and '
        'directory remaining under /world, including unchanged inputs. Use {kind, mode, content} for each '
        'file and {kind, mode} for each directory. Set kind to file or directory. ' + NORMALIZATION
    ),
}


def jsonl(rows):
    return ''.join(canonical(row) + '\n' for row in rows).encode()


def input_fixture(case):
    return {'argv': case.get('argv', []), 'stdin': base64.b64decode(case['stdin']).decode(),
            'env_overrides': case.get('env', {}), 'directories': case.get('directories', []),
            'files': {path: base64.b64decode(raw).decode() for path, raw in case.get('files', {}).items()}}


def full_relation(faulty, corrected):
    if faulty == corrected:
        return 'agreement'
    if (faulty['exit'], faulty['exception']) != (corrected['exit'], corrected['exception']):
        return 'status_divergence'
    if faulty['exit'] == 0:
        return 'success_world_divergence' if faulty['world'] != corrected['world'] else 'success_stream_divergence'
    return 'failure_observation_divergence'


def with_view(parent, prompt_before, prompt_after, answer, apply_view):
    initial = parent['initial_world']
    status = {k: answer[k] for k in ('exit', 'exception')}
    if apply_view == 'filesystem_delta':
        response = {**status, 'changes': world_delta(initial, answer['world'])}
        verifier = {'kind': 'neural_filesystem_delta', 'response_fields': sorted(response),
                    'initial_tree': initial, 'final_tree': answer['world'], 'expected_fields': canonical(status)}
    else:
        response = answer if apply_view == 'complete' else status
        verifier = {'kind': 'neural_interpreter_apply', 'expected_json': canonical(response)}
    key = sha(canonical([parent['pair_id'], parent['artifact_role'], apply_view]).encode())[:24]
    row_id = f'{INVENTORY}/{key}'
    return {**parent, 'id': row_id, 'task_id': row_id, 'apply_view': apply_view, 'verifier': verifier,
            'messages': [{'role': 'user', 'content': prompt_before + VIEWS[apply_view] + prompt_after},
                         {'role': 'assistant', 'content': canonical(response)}]}


def archive_rows():
    archive = json.loads(gzip.decompress(read_pin(ARCHIVE, ARCHIVE_SHA256)))
    for name, pins in ARTIFACTS.items():
        record = archive[name]
        old_umask = os.umask(0o002)
        try:
            observed, _ = execute_pair(record, pins)
        finally:
            os.umask(old_umask)
        for i, case in enumerate(record['cases']):
            faulty, corrected = (observed[role][i][1] for role in ('faulty', 'corrected'))
            relation = full_relation(faulty, corrected)
            rows = []
            for role, answer in [('faulty', faulty), ('corrected', corrected)]:
                parent = row_for(name, record, pins, role, i, answer, relation)
                parent['initial_world'] = fixture_world(input_fixture(case))
                prompt = parent['messages'][0]['content']
                before = prompt.split('Return one JSON object', 1)[0]
                _, after = prompt.split('\n\nImplementation\n', 1)
                rows.append([with_view(parent, before, '\n\nImplementation\n' + after, answer, level)
                             for level in ('status', 'filesystem_delta')])
            yield rows


def upstream_rows(name, project, cases, provenance, observations, evidence):
    for i, case in enumerate(cases):
        faulty, corrected = (observations[role][1][i] for role in ('faulty', 'corrected'))
        relation = full_relation(faulty, corrected)
        fixture = input_fixture(case)
        runtime = evidence['runtime']['version']
        fixture['env_overrides'] = environment(project)
        before = (
            f"Run {runtime} with -BS -m {project['module']} using the supplied implementation. "
            'The command starts in /world with LANG=C, TZ=UTC, umask 0002, the given argv suffix '
            'and environment overrides. The fixture starts with the listed files at mode 0664. '
        )
        if name == 'python-dotenv':
            before += 'Click 8.1.8 from the installed Python package is available. '
        if name == 'pyjson5':
            before += 'The supplied json5.g defines the generated parser productions. parser.py shows its Python runtime helpers. '
        before += '\n\n'
        rows = []
        for role, answer in [('faulty', faulty), ('corrected', corrected)]:
            source = provenance[role][0]
            sources = observations[role][0]
            prompt_sources = dict(sources)
            if name == 'pyjson5':
                parser = prompt_sources['json5/parser.py']
                prompt_sources['json5/parser.py'], _ = parser.split('    def _grammar_(self):', 1)
            implementation = '\n\n'.join(f'{path}\n```\n{body}```' for path, body in prompt_sources.items())
            after = '\n\nImplementation\n' + implementation + '\n\nFixture\n' + json.dumps(fixture, indent=2)
            parent = {
                'pair_id': f"{INVENTORY}/{name}/{case['name']}", 'artifact_role': role, 'split': project['split'],
                'outcome_relation': relation, 'passed': True, 'language': 'python', 'track': 'sampled_artifact_apply',
                'task_mode': 'neural_interpreter_apply', 'oss_repo': source['repo'], 'oss_commit': source['revision'],
                'oss_license': source['license'], 'provenance': provenance[role], 'initial_world': fixture_world(fixture),
                'fixture': {'input_sha256': sha(canonical(fixture).encode()),
                            'public_test': f"{source['repo']}/blob/{project['fix']}/{project['test']}",
                            'test_case': case['name'], 'public_test_sha256': evidence['fixture_blob_sha256']},
                'artifact': {'origin': 'upstream direct parent and fix', 'files': list(sources),
                             'source_bundle_sha256': sha(canonical(sources).encode()),
                             'prompt_source_sha256': sha(canonical(prompt_sources).encode())},
            }
            rows.append([with_view(parent, before, after, answer, level) for level in VIEWS])
        yield rows


def validate_pair(paired, renderer):
    from tinker_cookbook import renderers
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier

    scores = {}
    for mates in zip(*paired, strict=True):
        prompt_hashes = {sha(row['messages'][0]['content'].encode()) for row in mates}
        if mates[0]['outcome_relation'] != 'agreement' and len(prompt_hashes) != 2:
            raise ValueError(f"{mates[0]['pair_id']}: divergent native behavior has identical model inputs")
        for row, other in [mates, mates[::-1]]:
            answer = json.loads(row['messages'][-1]['content'])
            opposite = other['messages'][-1]['content']

            def grade(prediction):
                return dispatch_unified_verifier(row, prediction)['passed']

            swapped = grade(opposite)
            if not grade(json.dumps(answer, indent=2)) or swapped != (verified_observation(row) == verified_observation(other)):
                raise ValueError(f"{row['id']}: native or cross-pair verifier control failed")
            if grade(canonical({**answer, 'exit': answer['exit'] + 1})) or grade('{"exit":0,"exit":0}'):
                raise ValueError(f"{row['id']}: invalid response accepted")
            if 'changes' in answer:
                changes = answer['changes']
                if changes and grade(canonical({**answer, 'changes': {}})):
                    raise ValueError(f"{row['id']}: omitted filesystem changes accepted")
                if grade(canonical({**answer, 'changes': {**changes, '../outside': {'kind': 'directory', 'mode': '0775'}}})):
                    raise ValueError(f"{row['id']}: invalid filesystem path accepted")
            if 'world' in answer:
                for path, node in answer['world'].items():
                    if node['kind'] == 'file':
                        world = {**answer['world'], path: {**node, 'content': node['content'] + '\n'}}
                        if grade(canonical({**answer, 'world': world})):
                            raise ValueError(f"{row['id']}: mutated file content accepted")
            datums, length = build_multimodal_sft_datums(renderer, renderers.TrainOnWhat.CUSTOMIZED, row, max_ctx=24576)
            if not datums or any(not any(weight > 0 for weight in datum.loss_fn_inputs['weights'].data) for datum in datums):
                raise ValueError(f"{row['id']}: empty supervised answer")
            scores[row['id']] = {'context_tokens': length, 'gold_accepted': True, 'opposite_member_accepted': swapped,
                                 'observed_sha256': sha(canonical(verified_observation(row)).encode()),
                                 'prompt_sha256': sha(row['messages'][0]['content'].encode())}
    return scores


def export(out, upstreams):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    tokenizer = tokenizer_utils.get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tokenizer)
    rows = {'train': [], 'heldout': []}
    controls, sources, notices, train_notices, skipped = {}, {}, [], [], []

    def collect_pair(paired, split):
        try:
            controls.update(validate_pair(paired, renderer))
        except ValueError as exc:
            skipped.append({'pair_id': paired[0][0]['pair_id'], 'error': str(exc)})
            return
        rows[split].extend(row for member in paired for row in member)

    for paired in archive_rows():
        collect_pair(paired, 'train')
    for name in PROJECTS:
        try:
            _, project, cases, provenance, observations, evidence = next(collect_projects(upstreams, out, [name]))
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            skipped.append({'project': name, 'error': str(exc)})
            continue
        sources[name] = {**project, **evidence}
        notices.extend(evidence['notices'])
        if project['split'] == 'train':
            train_notices.extend(evidence['notices'])
        for paired in upstream_rows(name, project, cases, provenance, observations, evidence):
            collect_pair(paired, project['split'])
    for split, dataset in rows.items():
        if not dataset:
            raise ValueError(f'empty fault Apply split: {split}')
    repositories = {split: sorted({p['repo'].lower() for row in dataset for p in row['provenance']})
                    for split, dataset in rows.items()}
    if set(repositories['train']) & set(repositories['heldout']):
        raise ValueError('repository leakage across fault Apply splits')
    train, held = (jsonl(rows[k]) for k in ('train', 'heldout'))
    requests = jsonl({'id': row['id'], 'prompt': row['messages'][0]['content']} for row in rows['heldout'])
    receipt = {'train_sha256': sha(train), 'held_sha256': sha(held), 'held_requests_sha256': sha(requests),
               'rows': {split: len(dataset) for split, dataset in rows.items()}, 'train_rows': len(rows['train']),
               'train_supporting_notices': train_notices, 'repository_sets': repositories, 'skipped': skipped,
               'sources': sources, 'supporting_notices': notices, 'replays_per_artifact_fixture': 2,
               'archived_fixture_sha256': ARCHIVE_SHA256, 'renderer_model': MODEL, 'context_window': 24576,
               'controls': controls, 'baselines': {split: summarize(dataset)['groups'] for split, dataset in rows.items()}}
    shard = PREFIX + 'apply-train.jsonl'
    registry = {
        'inventory_entry': {'id': INVENTORY, 'operator': 'interpreter', 'evidence': 'native_reference',
                            'path': PREFIX + 'apply-report.json', 'rows': [shard], 'row_sha256': {shard: ['train_sha256']},
                            'select': ['train_sha256', 'train_rows', 'train_supporting_notices', 'replays_per_artifact_fixture',
                                       'archived_fixture_sha256', 'renderer_model', 'context_window'],
                            'workload': 'paired_native_cli_apply',
                            'effect': 'exact_exit_exception_streams_and_filesystem', 'supporting_notices': train_notices},
        'sources': [{'path': shard, 'inventory': INVENTORY, 'pool': 'single_turn_sources', 'dedup_group': INVENTORY,
                     'dedup_fields': ['pair_id', 'artifact_role', 'apply_view']}],
    }
    for name, raw in (('apply-train.jsonl', train), ('apply-held.jsonl', held), ('apply-held-requests.jsonl', requests),
                      ('apply-report.json', (json.dumps(receipt, indent=2, sort_keys=True) + '\n').encode()),
                      ('registry.json', (json.dumps(registry, indent=2, sort_keys=True) + '\n').encode())):
        write(out / name, raw)
    print(canonical({'rows': receipt['rows'], 'train_sha256': sha(train), 'held_sha256': sha(held),
                     'max_context_tokens': max(row['context_tokens'] for row in controls.values())}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/faulty-apply-curriculum')
    parser.add_argument('--upstreams', type=Path, default=ROOT / 'tmp/fault-pair-upstreams')
    args = parser.parse_args()
    export(args.out, args.upstreams)
