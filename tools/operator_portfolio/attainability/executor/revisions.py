#!/usr/bin/env python3
"""Replay pinned OSS revision pairs against separate, fresh mutable worlds."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'tools/transform_curriculum/shell_teacher/diagnostics/faulty_apply'))

from collect import canonical, final_world, observed_answer, sha, write
from curriculum import VIEWS, full_relation, jsonl, validate_pair, with_view
from score import fixture_world, summarize
from upstream import DOCFORMATTER_PYTHON, UNTOKENIZE, case, checked_repository, git, show
from tinker_multimodal import transform_cli, transform_script

PREFIX = 'executor-revision-pairs/'
INVENTORY = 'native-executor-revision-pairs'
MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'
DEPENDENCIES = {
    'untokenize': {**UNTOKENIZE, 'tree': 'untokenize.py', 'notice': 'LICENSE'},
    'tokenize-rt': {
        'repo': 'https://github.com/asottile/tokenize-rt', 'revision': 'ff77f4a108840bfeb0f5a4b0e51d9f1441bc9149',
        'license': 'MIT', 'tree': 'tokenize_rt.py', 'notice': 'LICENSE',
    },
    'tomlrt': {
        'repo': 'https://github.com/dimbleby/tomlrt', 'revision': 'bd475792e244173ae55d7a8a59d44565aa73776e',
        'license': 'MIT', 'tree': 'src/tomlrt', 'strip': 'src/', 'notice': 'LICENSE',
        'prompt_paths': ('tomlrt/_public.py', 'tomlrt/_parser.py', 'tomlrt/_scanner.py', 'tomlrt/_errors.py'),
    },
}
PROJECTS = {
    'mkdirp': {
        'repo': 'https://github.com/isaacs/node-mkdirp', 'license': 'MIT', 'split': 'train',
        'parent': 'c4bdf27449bf750c89bdb201b162ee659452e01f', 'fix': '282857b16c699a4b5f0c11c2160344c6049f76b3',
        'language': 'javascript', 'tree': ('index.js',), 'notice': 'LICENSE',
        'entry': ('-e', 'require("/target/index.js")(process.argv[1], 0o755, error => { '
                  'if (error) { console.error(error.message); process.exitCode = 1; } });'),
        'test': 'test/clobber.js',
    },
    'toml-sort': {
        'repo': 'https://github.com/pappasam/toml-sort', 'license': 'MIT', 'split': 'train',
        'parent': '6bcff12c5d156baa6897ca2a85f6d534af296e7c', 'fix': '24a2b755cc39b21bc893df71a8581a12db7ddbda',
        'language': 'python', 'tree': ('toml_sort',),
        'entry': ('-c', 'from toml_sort.cli import cli; cli()'), 'dependency': 'tomlrt', 'notice': 'LICENSE',
        'test': 'tests/test_cli.py',
    },
    'unify': {
        'repo': 'https://github.com/myint/unify', 'license': 'MIT', 'split': 'heldout',
        'parent': 'f14bdf7167ebb7a86559519e2315de38a960838e', 'fix': '7c4e085c422719653f2cce0c990de28951377f69',
        'language': 'python', 'tree': ('unify.py',), 'entry': ('/target/unify.py',),
        'dependency': 'untokenize', 'notice': 'unify.py', 'test': 'test_unify.py',
    },
    'add-trailing-comma': {
        'repo': 'https://github.com/asottile/add-trailing-comma', 'license': 'MIT', 'split': 'heldout',
        'parent': '4dff0db23760081a042a0fb507155f6a60544b87', 'fix': '00d404e423adebdf97d211b427ba8fb10874ca2e',
        'language': 'python', 'tree': ('add_trailing_comma.py',), 'entry': ('-c', 'import sys; from add_trailing_comma import main; sys.exit(main())'),
        'dependency': 'tokenize-rt', 'notice': 'LICENSE', 'test': 'tests/add_trailing_comma_test.py',
    },
}


def cases_for(name):
    """Reuse upstream regression inputs and compose them into multi-path invocations."""
    if name == 'mkdirp':
        return [
            case('clobber-existing-file', ['blocked'], files={'blocked': 'contents of the existing file\n'}),
            case('clobber-parent-file', ['blocked/child'], files={'blocked': 'contents of the existing file\n'}),
            case('create-relative-path', ['one/deep']),
            case('existing-directory', ['one'], files={'one/input': ''}),
        ]
    if name == 'toml-sort':
        malformed = 'key = [\n'
        unsorted = '[b]\nkey = 1\n\n[a]\nkey = 2\n'
        return [
            case('malformed-stdin', [], stdin=malformed),
            case('invalid-configuration', [], stdin=unsorted, files={'pyproject.toml': malformed}),
            case('malformed-file-keep-output', ['--output', 'output.toml', 'broken.toml'],
                 files={'broken.toml': malformed, 'output.toml': 'existing = true\n'}),
            case('missing-file-keep-output', ['--output', 'output.toml', 'broken.toml'],
                 files={'output.toml': 'existing = true\n'}),
            case('in-place-batch-partial', ['--in-place', 'one.toml', 'broken.toml', 'two.toml'],
                 files={'one.toml': unsorted, 'broken.toml': malformed, 'two.toml': unsorted}),
            case('in-place-batch-no-write', ['--in-place', 'one.toml', 'broken.toml', 'two.toml'],
                 files={'one.toml': malformed, 'broken.toml': malformed, 'two.toml': unsorted}),
            case('redirect-to-empty-existing-file', ['--output', 'output.toml'], files={'output.toml': ''}),
        ]
    if name == 'unify':
        original = 'if True:\n    x = "abc"\n'
        return [
            case('test_diff_with_missing_file', ['missing.py']),
            case('test_diff_with_empty_file', ['empty.py'], files={'empty.py': ''}),
            case('missing-file-and-in-place', ['--in-place', 'one.py', 'missing.py'], files={'one.py': original}),
        ]
    original = 'x(\n    1\n)\n'
    return [
        case('test_main_stdin_no_changes', ['-'], stdin='x = 5\n'),
        case('test_main_stdin_with_changes', ['-'], stdin=original),
        case('test_main_stdin_with_existing_dash_path', ['-'], stdin=original, files={'-': 'x = 5\n'}),
        case('stdin-after-in-place', ['one.py', '-', 'two.py'], stdin='x = 5\n', files={'one.py': original, 'two.py': original}),
    ]


def repository_files(checkout, revision, paths):
    names = git(checkout, 'ls-tree', '-r', '--name-only', revision, '--', *paths).decode().splitlines()
    return {path: show(checkout, revision, path) for path in names
            if path.endswith(('.py', '.js', '.json'))}


def pin(spec, revision):
    return {'repo': spec['repo'], 'revision': revision, 'license': spec['license']}


def notice(checkout, ref, filename, out):
    raw = git(checkout, 'show', f"{ref['revision']}:{filename}")
    digest = sha(raw)
    path = f'notices/{digest}'
    write(out / path, raw)
    return {**ref, 'path': filename, 'sha256': digest, 'runs_copy': PREFIX + path}


def native_observation(fixture, program, language):
    captures = []
    actual, _ = transform_cli.observe(fixture.copy(), program, world_observer=lambda world: captures.append(final_world(world)))
    observed = observed_answer(actual, captures[0], language)
    stderr = observed['stderr']
    if observed['exit'] and language == 'python' and stderr.startswith('Traceback (most recent call last):\n'):
        exception_line = stderr.rstrip().splitlines()[-1]
        observed['exception'] = exception_line.split(':', 1)[0].split('.')[-1]
    if observed['exit'] and language == 'javascript' and re.search(r'^Node\.js v', stderr, re.MULTILINE):
        match = re.search(r'^([A-Za-z]+Error)(?::| \[)', stderr, re.MULTILINE)
        if not match:
            raise ValueError(f'Unrecognized Node exception diagnostic: {stderr}')
        observed['exception'] = match[1]
    return observed


def run_revision(project, root_sources, dependency_sources, fixtures):
    language = project['language']
    if project.get('dependency') == 'untokenize':
        binary = DOCFORMATTER_PYTHON
        closure = subprocess.check_output(['nix-store', '-qR', str(binary.parents[1])], text=True).splitlines()
        mounts = tuple(arg for path in closure for arg in ('--ro-bind', path, path))
        argv = (str(binary), '-BS')
    else:
        mounts, argv = transform_script.runtime(language)
    entry = project['entry']
    env = {'PYTHONPATH': '/target', 'PYTHONUTF8': '1', 'PYTHONHASHSEED': '0'} if language == 'python' else {}
    if project.get('dependency') == 'untokenize':
        env['PYTHONWARNINGS'] = 'ignore::DeprecationWarning'
    env['TZ'] = 'UTC'
    runtime = subprocess.check_output([argv[0], '--version'], text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for path, body in (root_sources | dependency_sources).items():
            output = root / path
            output.parent.mkdir(exist_ok=True, parents=True)
            output.write_text(body, encoding='utf-8')
        program = transform_script.ScriptTarget((*mounts, '--ro-bind', work, '/target'), (*argv, *entry), root)
        outcomes = {}
        for fixture in fixtures:
            try:
                native_fixture = {**fixture, 'env': env}
                first = native_observation(native_fixture, program, language)
                if native_observation(native_fixture, program, language) != first:
                    raise ValueError('fresh native replays differ')
                outcomes[fixture['name']] = first
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                outcomes[fixture['name']] = {'error': str(exc)}
    with Path(argv[0]).open('rb') as binary:
        runtime_sha256 = hashlib.file_digest(binary, 'sha256').hexdigest()
    return outcomes, {
        'version': runtime, 'sha256': runtime_sha256,
        'argv': [*argv, *entry], 'env': env,
    }


def dependency_contract(name):
    return {
        None: '',
        'tomlrt': 'The included tomlrt 2.2.9 files are verbatim from the pinned parser dependency. '
                  'Source blocks start at line 1.',
        'untokenize': 'untokenize reconstructs Python source from the token stream.',
        'tokenize-rt': 'tokenize_rt converts Python source into lossless tokens and rejoins token text.',
    }[name]


def verify_traceback_sources(answer, sources):
    """Check that the prompt accounts for each target frame and source excerpt."""
    frames = re.finditer(r'^  File "/target/([^"\n]+)", line (\d+), [^\n]+(?:\n( {4}[^\n]*))?',
                         answer['stderr'], re.MULTILINE)
    for frame in frames:
        path, line, excerpt = frame.groups()
        source_lines = sources.get(path, '').splitlines()
        index = int(line) - 1
        if not 0 <= index < len(source_lines) or (excerpt and source_lines[index].strip() != excerpt.strip()):
            raise ValueError(f'Traceback frame {path}:{line} does not match public source')


def build_rows(name, project, sources, provenance, observations, runtime, test_sha):
    for native in cases_for(name):
        key = native['name']
        prior, fixed = (observations[role][key] for role in ('faulty', 'corrected'))
        if 'error' in prior or 'error' in fixed:
            yield key, None, [result['error'] for result in (prior, fixed) if 'error' in result]
            continue
        try:
            verify_traceback_sources(prior, sources['faulty'])
            verify_traceback_sources(fixed, sources['corrected'])
        except ValueError as exc:
            yield key, None, [str(exc)]
            continue
        fixture = {'argv': native['argv'], 'stdin': base64.b64decode(native['stdin']).decode(),
                   'files': {path: base64.b64decode(body).decode() for path, body in native['files'].items()}}
        initial = fixture_world(fixture)
        relation = full_relation(prior, fixed)
        rows = []
        for role, answer in [('faulty', prior), ('corrected', fixed)]:
            execution = runtime[role]
            source = provenance[role][0]
            before = (
                f"Run {execution['version']} with the command prefix {canonical(execution['argv'])}. "
                f"The command starts in /world with LANG=C, umask 0002, and environment overrides "
                f"{canonical(execution['env'])}. Arguments below follow the command prefix. "
                'Source and dependency modules are read-only under /target, outside the mutable world. '
                'Listed initial files are 0664 and listed or implied subdirectories are 0775. '
                f"{dependency_contract(project.get('dependency'))} "
                'For an uncaught exception use the final class name without a module prefix. '
            )
            after = ('\n\nImplementation\n' + '\n\n'.join(f'{path}\n```\n{body}```'
                     for path, body in sources[role].items()) + '\n\nFixture\n' + json.dumps(fixture, indent=2))
            parent = {
                'pair_id': f'{INVENTORY}/{name}/{key}', 'artifact_role': role, 'split': project['split'],
                'outcome_relation': relation, 'passed': True, 'language': project['language'],
                'track': 'sampled_artifact_apply', 'task_mode': 'neural_interpreter_apply',
                'oss_repo': source['repo'], 'oss_commit': source['revision'], 'oss_license': source['license'],
                'provenance': provenance[role], 'initial_world': initial,
                'fixture': {'input_sha256': sha(canonical(fixture).encode()), 'test_case': key,
                            'public_test': f"{source['repo']}/blob/{project['fix']}/{project['test']}",
                            'public_test_sha256': test_sha},
                'artifact': {'source_bundle_sha256': sha(canonical(sources[role]).encode()),
                             'command_prefix': execution['argv'], 'environment': execution['env'],
                             'runtime_sha256': execution['sha256']},
            }
            rows.append([with_view(parent, before, after, answer, level) for level in VIEWS])
        yield key, rows, []


def collect_project(name, project, upstreams, out):
    checkout = checked_repository(upstreams, name, project['repo'], project['fix'])
    if git(checkout, 'rev-parse', project['fix'] + '^').decode().strip() != project['parent']:
        raise ValueError('expected a direct parent and fix')
    dep_sources, prompt_dependencies, dep_pins, notices = {}, {}, [], []
    if dependency_name := project.get('dependency'):
        dependency = DEPENDENCIES[dependency_name]
        revision = dependency['revision']
        dep_checkout = checked_repository(upstreams, dependency_name, dependency['repo'], revision)
        dep_sources = {
            path.removeprefix(dependency.get('strip', '')): body
            for path, body in repository_files(dep_checkout, revision, (dependency['tree'],)).items()
        }
        dep_pins.append(pin(dependency, revision))
        notices.append(notice(dep_checkout, dep_pins[0], dependency['notice'], out))
        prompt_dependencies = {path: dep_sources[path] for path in dependency.get('prompt_paths', ())}
    sources, provenance, observations, runtime = {}, {}, {}, {}
    for role, revision in [('faulty', project['parent']), ('corrected', project['fix'])]:
        ref = pin(project, revision)
        sources[role] = repository_files(checkout, revision, project['tree'])
        provenance[role] = [ref, *dep_pins]
        notices.append(notice(checkout, ref, project['notice'], out))
        observations[role], runtime[role] = run_revision(project, sources[role], dep_sources, cases_for(name))
    test_sha = sha(git(checkout, 'show', f"{project['fix']}:{project['test']}"))
    public_sources = {role: revision_sources | prompt_dependencies for role, revision_sources in sources.items()}
    prompt_dependency_pins = [
        {**dep_pins[0], 'runtime_path': path, 'upstream_path': dependency.get('strip', '') + path,
         'sha256': sha(body.encode())}
        for path, body in prompt_dependencies.items()
    ]
    return build_rows(name, project, public_sources, provenance, observations, runtime, test_sha), notices, {
        'runtime': runtime, 'dependency_sha256': sha(canonical(dep_sources).encode()), 'test_sha256': test_sha,
        'public_dependency_files': prompt_dependency_pins,
    }


def export(out, upstreams, selected_splits):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    tokenizer = tokenizer_utils.get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tokenizer)
    rows = {split: [] for split in selected_splits}
    controls, sources, skipped = {}, {}, []
    notices = {split: [] for split in selected_splits}
    for name, project in PROJECTS.items():
        split = project['split']
        if split not in selected_splits:
            continue
        try:
            paired, attribution, evidence = collect_project(name, project, upstreams, out)
            for key, pair, errors in paired:
                if not errors:
                    try:
                        controls.update(validate_pair(pair, renderer))
                    except ValueError as exc:
                        errors = [str(exc)]
                if errors:
                    skipped.append({'project': name, 'test_case': key, 'errors': errors})
                    continue
                rows[split].extend(row for member in pair for row in member)
            notices[split].extend(attribution)
            sources[name] = evidence
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            skipped.append({'project': name, 'errors': [str(exc)]})
    repositories = {split: sorted({p['repo'].lower() for row in dataset for p in row['provenance']})
                    for split, dataset in rows.items()}
    missing = {}
    for split, dataset in rows.items():
        expected = {p['repo'].lower() for p in PROJECTS.values() if p['split'] == split}
        actual = {row['oss_repo'].lower() for row in dataset}
        if actual != expected:
            missing[split] = sorted(expected - actual)
    if missing:
        partial = out / 'incomplete'
        for split, dataset in rows.items():
            if dataset:
                write(partial / f'{split}.jsonl', jsonl(dataset))
        diagnostics = {'missing_repositories': missing, 'skipped': skipped}
        write(partial / 'report.json', (json.dumps(diagnostics, indent=2, sort_keys=True) + '\n').encode())
        raise ValueError(f'incomplete collection preserved under {partial}')
    if set(repositories.get('train', [])) & set(repositories.get('heldout', [])):
        raise ValueError('repository leakage across revision pair splits')
    exports = {}
    for split, dataset in rows.items():
        destination = 'train.jsonl' if split == 'train' else 'held.jsonl'
        raw = jsonl(dataset)
        write(out / destination, raw)
        exports[split] = sha(raw)
    if 'heldout' in rows:
        requests = jsonl({'id': row['id'], 'prompt': row['messages'][0]['content']} for row in rows['heldout'])
        write(out / 'held-requests.jsonl', requests)
        exports['held_requests'] = sha(requests)
    report = {
        'exports': exports, 'rows': {split: len(dataset) for split, dataset in rows.items()},
        'repository_sets': repositories, 'notices': notices, 'verified_native_replays': 2,
        'sources': sources, 'controls': controls, 'skipped': skipped, 'renderer_model': MODEL,
        'max_context_tokens': max(row['context_tokens'] for row in controls.values()),
        'baselines': {split: summarize(dataset)['groups'] for split, dataset in rows.items()},
    }
    if 'train' in rows:
        training_shard = PREFIX + 'train.jsonl'
        report['train_rows'] = len(rows['train'])
        report['train_repositories'] = repositories['train']
        report['train_public_dependency_files'] = [
            entry for name, source in sources.items() if PROJECTS[name]['split'] == 'train'
            for entry in source['public_dependency_files']
        ]
        registry = {
            'inventory_entry': {
                'id': INVENTORY, 'operator': 'interpreter', 'evidence': 'native_reference',
                'path': PREFIX + 'train-report.json', 'rows': [training_shard],
                'row_sha256': {training_shard: ['exports', 'train']},
                'select': ['exports', 'train_rows', 'train_repositories', 'verified_native_replays',
                           'renderer_model', 'train_public_dependency_files'],
                'workload': 'execution_of_pinned_upstream_revisions',
                'effect': 'process_status_streams_and_complete_final_filesystem',
                'supporting_notices': notices['train'],
            },
            'sources': [{
                'path': training_shard, 'inventory': INVENTORY, 'pool': 'single_turn_sources',
                'dedup_group': INVENTORY, 'dedup_fields': ['pair_id', 'artifact_role', 'apply_view'],
            }],
        }
        train_report = {key: report[key] for key in registry['inventory_entry']['select'] if key != 'exports'}
        train_report['exports'] = {'train': exports['train']}
        write(out / 'train-report.json', (json.dumps(train_report, indent=2, sort_keys=True) + '\n').encode())
        write(out / 'registry.json', (json.dumps(registry, indent=2, sort_keys=True) + '\n').encode())
    write(out / 'report.json', (json.dumps(report, indent=2, sort_keys=True) + '\n').encode())
    print(canonical({key: report[key] for key in ('exports', 'rows', 'max_context_tokens', 'skipped')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/executor-revision-pairs')
    parser.add_argument('--upstreams', type=Path, default=ROOT / 'tmp/fault-pair-upstreams')
    parser.add_argument('--split', choices=['train', 'heldout'])
    args = parser.parse_args()
    previous_umask = os.umask(0o002)
    try:
        export(args.out, args.upstreams, (args.split,) if args.split else ('train', 'heldout'))
    finally:
        os.umask(previous_umask)


if __name__ == '__main__':
    main()
