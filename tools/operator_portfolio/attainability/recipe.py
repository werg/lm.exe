#!/usr/bin/env python3
"""Build four Stage 17 warm-up phases from admitted operator course rows."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

PORTFOLIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PORTFOLIO))
from course import selections
from data_bundle import BUNDLE, TEMPLATE_DIR
from ledger import (POLICY, ROOT, lineages, read, require_reported_digest, require_train_language,
                    require_training_lineages, write)
from tinker_js.multimodal_stage17 import load_weighted_sft_pool

PHASES = ('returns', 'effects', 'full', 'whole')
MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'
FAULTS = 'faulty-apply-curriculum/apply-train.jsonl'
ARCHIVED = 'faulty-apply/apply-train.jsonl'
EXECUTOR = 'executor-revision-pairs/train.jsonl'
M4 = 'operator-graduated/m4.jsonl'
M4_PARENT = 'inkling-v17-stage5-m4-filesystem/train.jsonl'
PACKAGE = 'operator-graduated/pseudo.jsonl'
PACKAGE_PARENT = 'shared-vocabulary-control/executor.jsonl'
PACKAGE_ENCODER = 'shared-vocabulary-control/encoder.jsonl'
WHOLE_EXECUTOR = 'shared-vocabulary-multifile/executor.jsonl'
WHOLE_ENCODER = 'shared-vocabulary-multifile/encoder.jsonl'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def qualified_sources(runs, policy, manifest):
    inventories = {entry['id']: entry for entry in policy['inventory']}
    admitted = {source['path']: source for spec in policy['specialists'].values() for source in selections(spec)}
    partials = sorted(path for path, source in admitted.items() if source['inventory'].startswith('partial-native-'))
    paths = [FAULTS, ARCHIVED, EXECUTOR, M4, M4_PARENT, PACKAGE, PACKAGE_PARENT, PACKAGE_ENCODER,
             WHOLE_ENCODER, WHOLE_EXECUTOR, *partials]
    result = {}
    for path in paths:
        source = admitted[path]
        spec = inventories[source['inventory']]
        if spec['evidence'] != 'native_reference' or path not in spec['row_sha256']:
            raise ValueError(f'{path}: source needs a pinned native course receipt')
        receipt, _ = read((ROOT if spec.get('repository_relative') else runs) / spec['path'])
        shard = (runs / path).resolve()
        with shard.open('rb') as raw:
            sha256 = hashlib.file_digest(raw, 'sha256').hexdigest()
        require_reported_digest(spec, receipt, path, sha256)
        if (path not in manifest['sources'] or manifest['entries'][path]['sha256'] != sha256
                or manifest['sources'][path]['inventory'] != source['inventory']
                or manifest['sources'][path]['pool'] != source['pool']):
            raise ValueError(f'{path}: source does not match canonical bundle admission')
        config = {'path': str(shard), 'name': path, 'required': True, 'sha256': sha256}
        rows = load_weighted_sft_pool([config])
        row_ids = set()
        for row in rows:
            pins = lineages(row)
            if row['split'] != 'train' or not pins or row['id'] in row_ids:
                raise ValueError(f"{path}: missing train lineage or repeated row ID {row['id']}")
            require_train_language(row)
            require_training_lineages(pins, row)
            row_ids.add(row['id'])
        result[path] = {'config': config, 'pool': source['pool'], 'rows': rows}
    return result, partials


def user(row):
    return next(message['content'] for message in row['messages'] if message['role'] == 'user')


def artifact(row):
    values = row.get('artifact') or row.get('metadata') or row
    value = (values.get('tree_sha256') or values.get('source_bundle_sha256') or values.get('artifact_sha256')
             or values.get('binary_sha256') or row.get('artifact_sha256'))
    if not value:
        raise ValueError(f"{row['id']}: missing frozen artifact identity")
    return value


def shelf(sources, *paths):
    return [row for path in paths for row in sources[path]['rows']]


def match_observation(groups):
    links = []
    for key, views in groups.items():
        if set(views) != {'returns', 'effects', 'full'}:
            raise ValueError(f'{key}: expected one projection, effect and same-input full anchor')
        status, effects, full = (views[stage] for stage in PHASES[:3])
        if (len({artifact(row) for row in views.values()}) != 1
                or len({digest(row.get('artifact')) for row in views.values()}) != 1):
            raise ValueError(f'{key}: graded exercise and full anchor have different artifacts')
        links.append({'projected': status['id'], 'effects': effects['id'], 'full': full['id'],
                      'native_input_sha256': key[-1], 'artifact_sha256': artifact(full)})
    return links


def build_phases(sources, partials):
    by_id = {}
    phase = defaultdict(list)
    for path, source in sources.items():
        for row in source['rows']:
            if row['id'] in by_id:
                raise ValueError(f"duplicate ID across course sources: {row['id']}")
            by_id[row['id']] = (path, row)

    groups = defaultdict(dict)

    def add(key, stage, row):
        if stage in groups[key]:
            raise ValueError(f'{key}: duplicate {stage} observation')
        groups[key][stage] = row
        phase[stage].append(row['id'])

    cli_stages = {'status': 'returns', 'filesystem_delta': 'effects', 'complete': 'full'}
    for row in shelf(sources, FAULTS, ARCHIVED, EXECUTOR, *partials):
        fixture = row['fixture']['input_sha256']
        key = (row['pair_id'], row['artifact_role'], fixture)
        add(key, cli_stages[row.get('apply_view', 'complete')], row)

    producers = []
    for path, marker, projected in ((M4, '\n\nInitial tree:\n', 'streams'), (PACKAGE, '\nEntry:', 'calls')):
        for row in shelf(sources, path):
            role = row['task_mode']
            if role == 'full':
                continue
            parent_id = row['parent_task_id']
            parent_path, parent = by_id[parent_id]
            is_m4 = path == M4
            if parent_path != (M4_PARENT if is_m4 else PACKAGE_PARENT):
                raise ValueError(f"{row['id']}: unexpected parent source {parent_path}")
            full = by_id[f'operator-graduated/full/{parent_id}'][1] if is_m4 else parent
            shown = user(row).split(marker, 1)[1]
            if shown != user(full).split(marker, 1)[1] or artifact(full) != artifact(parent):
                raise ValueError(f"{row['id']}: artifact or input differs from full Apply")
            key = (full['id'], digest(shown))
            add(key, {projected: 'returns', 'effects': 'effects'}[role], row)
            if 'full' in groups[key]:
                continue
            add(key, 'full', full)
            if is_m4:
                compiler = by_id[parent_id.removesuffix('/apply') + '/compile'][1]
                if artifact(compiler) != artifact(full):
                    raise ValueError(f"{full['id']}: compiler does not produce the native Apply artifact")
                phase['whole'].extend([compiler['id'], parent_id])
                producers.append({'produce': compiler['id'], 'apply': full['id'], 'additional_apply': parent_id,
                                  'artifact_sha256': artifact(full)})
            else:
                encoder = by_id[parent_id.replace('/executor/', '/encoder/', 1)][1]
                link_package(encoder, full)
                phase['whole'].append(encoder['id'])
                producers.append({'produce': encoder['id'], 'apply': full['id'], 'artifact_sha256': artifact(full)})

    for full in shelf(sources, WHOLE_EXECUTOR):
        encoder = by_id[full['id'].replace('/executor/', '/encoder/', 1)][1]
        link_package(encoder, full)
        phase['whole'].extend([encoder['id'], full['id']])
        producers.append({'produce': encoder['id'], 'apply': full['id'], 'artifact_sha256': artifact(full)})
    links = match_observation(groups)
    for views in groups.values():
        if by_id[views['full']['id']][0] != EXECUTOR:
            continue
        invocation = {user(row).partition('\n\nImplementation\n')[2] for row in views.values()}
        if len(invocation) != 1 or not next(iter(invocation)):
            raise ValueError(f"{views['full']['id']}: executor views show different source or input")
    if not all(phase[stage] for stage in PHASES):
        raise ValueError('each warm-up phase requires qualified exercises')
    return by_id, phase, links, producers


def link_package(encoder, executor):
    if (artifact(encoder) != artifact(executor)
            or encoder['native_corpus_id'] != executor['native_corpus_id']
            or encoder['native_output_sha256'] != executor['native_output_sha256']):
        raise ValueError(f"{executor['id']}: encoder and executor describe different native packages or inputs")


def phase_config(sources, by_id, identifiers, *, kind, phase, out, steps, initial_checkpoint):
    by_pool = defaultdict(lambda: defaultdict(list))
    for identifier in identifiers:
        path, row = by_id[identifier]
        pool = 'sft_sources' if kind == 'sft' else sources[path]['pool']
        if pool == 'single_turn_sources' and not isinstance(row.get('verifier'), dict):
            raise ValueError(f'{identifier}: single-turn RL requires a verifier')
        by_pool[pool][path].append(identifier)
    pools = {pool: [{**sources[path]['config'], 'training_row_ids': sorted(ids)}
                    for path, ids in sorted(paths.items())] for pool, paths in by_pool.items()}
    for path_records in pools.values():
        actual = [row['id'] for row in load_weighted_sft_pool(path_records)]
        expected = [identifier for source in path_records for identifier in source['training_row_ids']]
        if sorted(actual) != sorted(expected):
            raise ValueError(f'{kind}/{phase}: recipe disagrees with trainer loader')
    config = {'model': MODEL, 'initial_checkpoint': initial_checkpoint, 'shared_candidate_ids': True,
              'max_ctx': 24576, 'num_tracks': [], 'output_dir': str(out / 'training' / f'{phase}-{kind}'), **pools}
    if kind == 'sft':
        return {**config, 'total_steps': steps, 'num_train_tasks': 0, 'num_eval_tasks': 0, 'calib_warmup_steps': 0,
                'num_every_n_steps': 0, 'sft_batch_size': 4}
    return {**config, 'rl_steps': steps, 'num_every_n_steps': 0, 'checkpoint_every': steps,
            'single_tasks_per_step': 2 if 'single_turn_sources' in pools else 0, 'vloop_tasks_per_step': 0,
            'likelihood_rl_tasks_per_step': 2 if 'likelihood_rl_sources' in pools else 0}


def training_dry_run(kind, path):
    module = 'multimodal_stage17' if kind == 'sft' else 'stage17b_unified_rl'
    result = subprocess.run([sys.executable, '-m', 'tinker_js.' + module, '--config', str(path), '--dry-run'],
                            cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(result.stdout[result.stdout.rfind('\n{') + 1:])


def validate_rendered(sources, by_id, selections):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, resolve_thinking_token_ids
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tokenizer)
    thinking_ids = resolve_thinking_token_ids(renderer, tokenizer)
    sft_lengths, likelihood, metrics = {}, set(), {}
    for phase, identifiers in selections.items():
        likelihood_count = 0
        for identifier in identifiers:
            path, row = by_id[identifier]
            if identifier not in sft_lengths:
                datums, length = build_multimodal_sft_datums(
                    renderer, renderers.TrainOnWhat.CUSTOMIZED, row, max_ctx=24576,
                )
                if not datums or length > 24576 or any(
                    not any(weight > 0 for weight in datum.loss_fn_inputs['weights'].data) for datum in datums
                ):
                    raise ValueError(f'{identifier}: missing supervised targets within the context limit')
                sft_lengths[identifier] = length
            if sources[path]['pool'] == 'likelihood_rl_sources':
                if identifier not in likelihood:
                    turns = extract_turn_targets_from_row(renderer, row, thinking_ids, effort=0.5, max_ctx=24576)
                    if not turns:
                        raise ValueError(f'{identifier}: missing likelihood targets within the context limit')
                    likelihood.add(identifier)
                likelihood_count += 1
        metrics[phase] = {'likelihood_rows_with_targets': likelihood_count,
                          'max_context_tokens': max(sft_lengths[identifier] for identifier in identifiers)}
    return {'distinct_sft_rows': len(sft_lengths), 'distinct_likelihood_rows': len(likelihood), 'by_phase': metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--policy', type=Path, help='defaults to the restored bundle policy when present')
    parser.add_argument('--manifest', type=Path, default=BUNDLE / 'manifest.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/operator-attainability')
    parser.add_argument('--phase', choices=PHASES)
    parser.add_argument('--initial-checkpoint', help='Training checkpoint from the previous phase')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--trainer-dry-run', action='store_true')
    args = parser.parse_args()
    if args.steps < 1 or args.initial_checkpoint and args.phase is None:
        parser.error('steps must be positive, and setting a checkpoint requires --phase')
    restored_policy = args.runs / TEMPLATE_DIR / 'portfolio.train.json'
    policy_path = args.policy or (restored_policy if restored_policy.is_file() else POLICY)
    policy, policy_sha = read(policy_path)
    manifest, manifest_sha = read(args.manifest)
    if policy_sha not in {manifest['policy_sha256'],
                          manifest['entries'][f'{TEMPLATE_DIR}/portfolio.train.json']['sha256']}:
        raise ValueError('portfolio policy does not match bundle manifest')
    sources, partials = qualified_sources(args.runs, policy, manifest)
    by_id, phases, links, producers = build_phases(sources, partials)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt = {'policy_sha256': policy_sha, 'bundle_manifest_sha256': manifest_sha, 'bundle_id': manifest['bundle_id'],
               'source_sha256': {path: src['config']['sha256'] for path, src in sources.items()},
               'same_input_observations': links, 'artifact_handoffs': producers, 'phases': {}}
    failed = []
    selected_rows = {}
    for stage in (args.phase,) if args.phase else PHASES:
        anchors = [] if stage in ('returns', 'full') else phases['full']
        identifiers = selected_rows[stage] = phases[stage] + anchors
        evidence = receipt['phases'][stage] = {
            'focus_row_ids': phases[stage], 'full_anchor_row_ids': [] if stage == 'returns' else phases['full'],
        }
        for kind in ('sft', 'rl'):
            path = out / f'{stage}-{kind}.json'
            config = phase_config(sources, by_id, identifiers, kind=kind, phase=stage, out=out,
                                  steps=args.steps, initial_checkpoint=args.initial_checkpoint)
            write(path, config)
            evidence[kind] = {'config_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                              'row_ids': identifiers, 'rows': len(identifiers)}
            if args.trainer_dry_run:
                try:
                    evidence[kind]['trainer_dry_run'] = training_dry_run(kind, path)
                except (ValueError, subprocess.SubprocessError) as exc:
                    failed.append(f'{stage}/{kind}')
                    evidence[kind]['trainer_dry_run_error'] = str(exc)
    if args.trainer_dry_run and not failed:
        receipt['all_rows_rendered'] = validate_rendered(sources, by_id, selected_rows)
    write(out / 'receipt.json', receipt)
    print(json.dumps({phase: {kind: evidence[kind]['rows'] for kind in ('sft', 'rl')}
                      for phase, evidence in receipt['phases'].items()}))
    if failed:
        raise SystemExit('Trainer dry-runs failed: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
