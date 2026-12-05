"""Build native-verified repairs for JavaScript argument defaults in two Python ports."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TEACHER = HERE.parents[1]
ROOT = HERE.parents[4]
sys.path[:0] = [str(ROOT / 'tools/transform_curriculum/editorconfig'), str(TEACHER),
                str(TEACHER / 'diagnostics/bounded_ports')]
import collect as helpers
from ports import INDENT, NORMALIZE, REPAIRS
from project import checked_call
from replay import Renderer
from tinker_multimodal import repo_snapshot
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.writing_packet import install_prompt

BASE = 'api-default-repair'
PROJECTS = {
    'normalize-path': ('jonschlinkert/normalize-path', '52c3a95ebebc2d98c1ad7606cbafa7e658656899', 'LICENSE',
                       'normalizePath', NORMALIZE),
    'indent-string': ('sindresorhus/indent-string', '4d37be9198352c1ff458e377d60a88797f0cd666', 'license',
                      'indentString', INDENT),
}
CAPTURE = '''
function wrap(...args) {
  const encoded = args.map(value => value === undefined ? {'$undefined': true} : value);
  try {
    const value = api(...args);
    console.error(JSON.stringify([encoded, {value}]));
    return value;
  } catch (error) {
    console.error(JSON.stringify([encoded, {exception: error.name, message: error.message}]));
    throw error;
  }
}
'''
CONSUMER = '''import json
import sys
from port import API


def run(args):
    try:
        return {'value': API(*args)}
    except (TypeError, ValueError) as error:
        return {'exception': type(error).__name__, 'message': str(error)}


json.dump([run(args) for args in json.load(sys.stdin)], sys.stdout)
'''


def capture(name, files):
    test = files['test.js']
    if name == 'normalize-path':
        capture_name = 'capture.cjs'
        wrapper = "const api = require('./index.js');\n" + CAPTURE + 'module.exports = wrap;\n'
        test = test.replace("require('mocha');", "var {describe, it} = require('node:test');")
        test = test.replace("require('minimist')(process.argv.slice(2))", '{}')
        test = test.replace("require('./')", "require('./capture.cjs')")
        # Reuse an exact upstream trailing-separator path, altering only argument presence or identity.
        # Construct JavaScript literals from Python strings to preserve the original single backslashes.
        extra = json.dumps([[r'foo\bar\baz' + '\\', value] for value in (None, 0, '')])
    else:
        capture_name = 'capture.mjs'
        wrapper = "import api from './index.js';\n" + CAPTURE + 'export default wrap;\n'
        test = test.replace("from './index.js'", "from './capture.mjs'")
        extra = json.dumps([['foo', 1, None], ['foo', 1, {}], ['foo', 0, None]])
    runner = {'normalize-path': 'normalize', 'indent-string': 'indentString'}[name]
    test += f'\nfor (const args of {extra}) {{ try {{ {runner}(...args); }} catch {{}} }}\n'
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        for path, body in {**files, capture_name: wrapper, 'test.js': test}.items():
            (work / path).write_text(body)
        results = []
        for _ in range(2):
            proc = subprocess.run(['node', 'test.js'], cwd=work, capture_output=True, check=True, timeout=30)
            if b'# fail 0' not in proc.stdout or b'# pass 0\n' in proc.stdout:
                raise ValueError(f'{name}: upstream assertions did not run successfully')
            results.append([json.loads(line) for line in proc.stderr.splitlines()])
    if results[0] != results[1]:
        raise ValueError(f'{name}: nondeterministic upstream outcomes')
    values = {}
    for args, result in results[0]:
        if {'$undefined': True} in args:
            continue  # The JSON CLI preserves omitted positions, but cannot transport undefined.
        key = helpers.dump(args)
        if values.setdefault(key, result) != result:
            raise ValueError(f'{name}: conflicting values for {args}')
    return values, len(results[0])


def encode(value):
    return base64.b64encode(helpers.dump(value).encode()).decode()


def contract():
    return {'language': 'python', 'entry': 'main.py', 'build_cmd': [],
            'run_interface': {'kind': 'cli', 'exports': ['program']}}


def task(name, upstreams):
    repo, revision, license_path, api, starter = PROJECTS[name]
    pin = dict(repo=f'https://github.com/{repo}', revision=revision, license='MIT')
    tree = helpers.ensure(upstreams / name, pin)
    files = {path: helpers.blob(tree, pin, path).decode() for path in ('index.js', 'test.js', 'package.json', license_path)}
    values, captured = capture(name, files)
    path = r'foo\bar\baz' + '\\'
    public_inputs = {
        'normalize-path': [[path], [path, None], [path, False]],
        'indent-string': [['foo\nbar'], ['foo', None], ['foo', 1, None], ['foo', 1, {}]],
    }[name]
    public_keys = {helpers.dump(args) for args in public_inputs}
    public = {}
    private = []
    for index, (key, result) in enumerate(values.items()):
        # One call per fixture gives the public failure a localized argument list and expected outcome.
        fixture = {'id': f'{name}-{index:02}', 'stdin': encode([json.loads(key)]), 'stdout_codec': 'json',
                   'expected': {'exit': 0, 'stdout': encode([result]), 'stderr': '',
                                'world_sha256': repo_snapshot.manifest_digest([])}}
        if key in public_keys:
            public[key] = fixture
        else:
            private.append(fixture)
    if len(public) != len(public_inputs) or not private:
        raise ValueError(f'{name}: incomplete API fixture coverage')
    ident = f'{BASE}/{name}'
    verifier = {'kind': 'repo_transform_cli', 'target_contract': contract(), 'workspace_files': {path: body for path, body in files.items() if path != 'test.js'},
                'target_starter_files': {'port.py': starter, 'main.py': CONSUMER.replace('API', api),
                                         license_path: files[license_path]},
                'required_source_copies': {license_path: license_path}, 'target_edit_files': ['port.py'],
                'expose_public_cli_worlds': True, 'public_cases': [public[helpers.dump(args)] for args in public_inputs],
                'private_cases': private}
    row = {'id': ident, 'task_id': ident, 'split': 'train', 'language': 'python', 'source_language': 'javascript',
           'source_entry': 'index.js', 'oss_repo': pin['repo'], 'oss_commit': revision, 'oss_license': 'MIT',
           'provenance': [pin], 'verifier': verifier,
           'prompt': f'Repair the Python port of {name} in dst://port.py. The installed consumer imports '
                     f'{api} directly and calls it with each argument list. Match upstream default and explicit '
                     'argument behavior, returned values and exception classes and messages. The consumer reads '
                     'the batches from stdin and emits semantic JSON. Preserve empty stderr and the input filesystem. '
                     'Run the public tests to diagnose the defect, repair it, rerun the tests and submit the passing target.'}
    return row, (license_path, files[license_path]), {
        'upstream_calls_captured': captured, 'upstream_test_sha256': helpers.digest(files['test.js'].encode()),
    }


def scrub_test(env):
    message = env.messages[-1]
    value = json.loads(message['content'])
    value.pop('run_seconds', None)
    message['content'] = helpers.dump(value)


def test(env):
    result = checked_call(env, 'repo.run_test', {})
    scrub_test(env)
    return result


def replay_prefix(env, receipt, renderer):
    from student_prefix import mask_prefix

    sys.path.insert(0, str(HERE.parents[2]))
    from agent_teacher import prompt_for, sha, visible_prefix

    if receipt['model'] != renderer.model or not receipt['samples']:
        raise ValueError('Student prefix model or samples are missing')
    raw_prefix = visible_prefix(renderer.renderer, 0)
    target = env._require_ws() / 'dst'
    initial_tree = repo_snapshot.snapshot(target)
    public = None
    for sample in receipt['samples']:
        prompt = prompt_for(renderer.renderer, env, 0, raw_prefix)
        if sample['prompt_sha256'] != sha(prompt.to_ints()):
            raise ValueError('Student action was sampled against a different prompt')
        if sample['tool'] not in ('repo.read', 'repo.atlas', 'repo.run_test') or sample['stop_reason'] != 'stop':
            raise ValueError('Student prefix contains an unexpected action')
        reply = env.step(sample['visible'])
        result = reply.tool_result or {}
        if reply.done or reply.tool_name != sample['tool'] or result.get('ok') != sample['ok']:
            raise ValueError('Student tool replay changed its outcome')
        if reply.tool_name == 'repo.run_test':
            scrub_test(env)
            if result.get('reason') == 'semantic_mismatch':
                public = result
            if (public is not None) != sample['native_failure']:
                raise ValueError('Student native public failure changed during replay')
    if repo_snapshot.snapshot(target) != initial_tree:
        raise ValueError('Read and test student prefix changed the seeded target')
    mask_prefix(env.messages)
    return public, {'model': receipt['model'], 'checkpoint': receipt['checkpoint'],
                    'masked_actions': len(receipt['samples']), 'native_public_failure': public is not None,
                    'tree_sha256': initial_tree, 'receipt_sha256': helpers.digest(helpers.dump(receipt).encode())}


def project(row, out, renderer, prefix):
    with tempfile.TemporaryDirectory() as work, create_interactive_env(
        row, artifact_dir=Path(work), repo_store=out / 'artifacts', max_turns=32, obs_role='tool',
    ) as env:
        packet = install_prompt(env, row, 'incremental')
        name = row['id'].rsplit('/', 1)[-1]
        sampled_failure, prefix_metadata = replay_prefix(env, prefix, renderer) if prefix else (None, None)
        public = [sampled_failure if sampled_failure is not None else test(env)]
        for case_index, (old, new) in enumerate(REPAIRS[name], start=1):
            failure = public[-1]
            if (failure['passed'] or failure.get('reason') != 'semantic_mismatch'
                    or failure.get('case_index') != case_index):
                raise ValueError(f"{row['id']}: expected a native mismatch on public case {case_index}: {failure}")
            checked_call(env, 'repo.edit', {'edits': [{'file': 'dst://port.py', 'old': old, 'new': new}]})
            public.append(test(env))
        before, after = public[0], public[-1]
        if not after['passed']:
            raise ValueError(f"{row['id']}: repaired public fixture failed: {after}")
        verdict = env.step('The public tests pass after the argument-default repair. Submit the target.')
        if not verdict.passed or not verdict.metrics.get('submitted_final'):
            raise ValueError(f"{row['id']}: private verification failed: {verdict.metrics}")
        artifact = verdict.metrics['artifact']
        if artifact != after['artifact'] or artifact['tree_sha256'] == before['artifact']['tree_sha256']:
            raise ValueError('Submission differs from the verified repair')
        messages = env.messages
        if len([m for m in messages if m['role'] == 'assistant' and m.get('trainable') is not False]) != (
                2 * len(REPAIRS[name]) + 2 - int(sampled_failure is not None)):
            raise ValueError('Expected test, repair, retest and final submission messages')
        for message in messages:
            if message['role'] == 'assistant' and message.get('trainable') is not False:
                message['trainable'] = True
        output = {k: v for k, v in row.items() if k not in ('verifier', 'prompt')}
        output.update(passed=True, task_mode='repo_transform_cli', source='native_verified_authored_teacher_repair',
                      artifact=artifact, artifact_id=artifact['artifact_id'], messages=messages,
                      mechanistic_trace='A native public direct-import test rejects the starter. Repair the localized '
                                        'default or argument identity check. Retest the exact tree before submission.')
        if prefix_metadata:
            output['student_prefix'] = prefix_metadata
        return output, {'student_prefix': prefix_metadata, 'public_sequence': [{k: v for k, v in observation.items() if k != 'run_seconds'}
                                             for observation in public],
                        'artifact': artifact, 'prompt_sha256': helpers.digest(packet.encode()),
                        'loaders': renderer.verify(output), 'native_private_cases': len(row['verifier']['private_cases'])}


def verify_interactive(shard, artifacts, renderer, demonstrations):
    from tinker_js.multimodal_stage17 import hydrate_multimodal_messages, load_weighted_sft_pool
    from tinker_js.stage17b_unified_rl import _resolve_vloop_max_turns, compute_visual_loop_reward
    from tinker_multimodal.multi_env import classify_interactive_env
    from tinker_multimodal.visual_loop import format_tool_call

    rows = load_weighted_sft_pool([{'path': str(shard), 'name': BASE, 'required': True}], seed=23)
    expected = {row['task_id']: row for row in demonstrations}
    if len(rows) != len(expected) or {row['task_id'] for row in rows} != set(expected):
        raise ValueError('Normal Stage17 visual-loop loader changed the interactive task set')
    results = {}
    for row in rows:
        name = row['task_id'].rsplit('/', 1)[-1]
        if row['split'] != 'train' or classify_interactive_env(row) != 'large_repo_loop':
            raise ValueError(f'{name}: interactive task was filtered by the trainer')
        with tempfile.TemporaryDirectory() as work, create_interactive_env(
            row, artifact_dir=Path(work), repo_store=artifacts, obs_role='tool',
            max_turns=_resolve_vloop_max_turns(row, 8),
        ) as env:
            workspace = env._require_ws()
            starter = repo_snapshot.snapshot(workspace / 'dst')
            source = env.source_digest
            initial = list(env.messages)
            if env.turn != 0 or len(initial) != 1 or initial[0]['role'] != 'user':
                raise ValueError(f'{name}: unexpected initial learner conversation')
            prompt = initial[0]['content']
            files = sorted(str(path.relative_to(workspace / 'src')) for path in (workspace / 'src').rglob('*'))
            public = workspace / 'public'
            if files != sorted(row['verifier']['workspace_files']) or 'test.js' in files:
                raise ValueError(f'{name}: learner source contains an unexpected file')
            if {folder.name for folder in public.iterdir()} != {str(i) for i in range(len(env.public_cases))}:
                raise ValueError(f'{name}: unexpected materialized fixture directories')
            for i, case in enumerate(env.public_cases):
                if (public / str(i) / 'stdin').read_bytes() != base64.b64decode(case['stdin']):
                    raise ValueError(f'{name}: visible fixture input differs')
            if any(case['stdin'] in prompt or case['id'] in prompt for case in env.private_cases):
                raise ValueError(f'{name}: concealed fixture appears in the learner prompt')
            hydrated = hydrate_multimodal_messages(initial, repo_root=ROOT, training=False)
            tokens = int(renderer.renderer.build_generation_prompt(hydrated, effort=renderer.effort).length)
            if tokens >= 65536:
                raise ValueError(f'{name}: initial trainer prompt does not fit')
            paths = ['src://index.js', 'src://test.js', 'public://0/stdin', f'public://{len(env.public_cases)}/stdin']
            views = checked_call(env, 'repo.read', {'requests': [{'path': path} for path in paths]})['results']
            if [view['ok'] for view in views] != [True, False, True, False]:
                raise ValueError(f'{name}: source and fixture access do not match visibility policy')
            protected = env.step(format_tool_call('repo.edit', {'edits': [{'file': 'dst://main.py', 'content': ''}]}))
            if protected.tool_result['ok'] or repo_snapshot.snapshot(workspace / 'dst') != starter:
                raise ValueError(f'{name}: learner was able to change the independent API consumer')
            reset_after_denial = env.reset()
            if reset_after_denial != initial or env.turn != 0:
                raise ValueError(f'{name}: learner reset changed the initial conversation')
            rejected = env.step('Submit the initial workspace.')
            if rejected.passed or rejected.metrics.get('reason') != 'semantic_mismatch' or not env.done:
                raise ValueError(f'{name}: starter submission failed to reach the native grading branch')

            # Both runs start at the ordinary learner reset and reach the same submitted artifact.
            repeats = []
            for _ in range(2):
                if env.reset() != initial or env.turn != 0 or env.done or env.source_digest != source:
                    raise ValueError(f'{name}: trainer reset did not restore an initial episode')
                if repo_snapshot.snapshot(env._require_ws() / 'dst') != starter:
                    raise ValueError(f'{name}: repaired files carried over to a fresh episode')
                current = test(env)
                failed_indices = []
                for index, (old, new) in enumerate(REPAIRS[name], 1):
                    if current['passed'] or current.get('reason') != 'semantic_mismatch' or current.get('case_index') != index:
                        raise ValueError(f'{name}: normal learner path missed a seeded argument failure')
                    failed_indices.append(index)
                    checked_call(env, 'repo.edit', {'edits': [{'file': 'dst://port.py', 'old': old, 'new': new}]})
                    current = test(env)
                verdict = env.step('Submit the passing target.')
                artifact = verdict.metrics.get('artifact')
                if (not current['passed'] or not verdict.passed or not env.done or not verdict.metrics.get('submitted_final')
                        or artifact != current['artifact'] or artifact != expected[row['task_id']]['artifact']):
                    raise ValueError(f'{name}: normal learner submission differs from the verified demonstration')
                reward = compute_visual_loop_reward(final_passed=verdict.passed, final_score=float(verdict.metrics['score']),
                                                    turn1_score=0, any_truncated=False, used_tool=True)
                if reward <= 0:
                    raise ValueError(f'{name}: qualified lesson did not earn positive normal trainer reward')
                repeats.append({'public_failure_case_indices': failed_indices, 'turns': env.turn,
                                'artifact_id': artifact['artifact_id'], 'trainer_reward': reward})
            if repeats[0] != repeats[1]:
                raise ValueError(f'{name}: normal learner replays diverged')
            # A public-passing regression must still fail at final submission on the concealed panel.
            old, new = {
                'normalize-path': ('if stripTrailing is not False and segments',
                                   "if stripTrailing is not False and stripTrailing != '' and segments"),
                'indent-string': ('if count < 0:', 'if count < -1:'),
            }[name]
            env.reset()
            changes = [{'file': 'dst://port.py', 'old': old, 'new': new} for old, new in (*REPAIRS[name], (old, new))]
            checked_call(env, 'repo.edit', {'edits': changes})
            public_pass = test(env)
            private_reject = env.step('Submit the public-passing candidate.')
            if (not public_pass['passed'] or private_reject.passed or private_reject.metrics.get('reason') != 'semantic_mismatch'
                    or private_reject.metrics.get('case_index', 0) < len(env.public_cases)):
                raise ValueError(f'{name}: concealed panel did not reject the public-passing negative control')
            results[name] = {**repeats[0], 'replays': len(repeats), 'initial_target_sha256': starter,
                             'initial_prompt_tokens': tokens, 'visible_source_files': files,
                             'public_cases': len(env.public_cases), 'concealed_cases': len(env.private_cases),
                             'starter_submission_rejected': True, 'consumer_edit_rejected': True,
                             'public_passing_regression_rejected': True}
    return results


def export(out, upstreams, prefixes):
    out.mkdir(parents=True, exist_ok=True)
    renderer = Renderer()
    reports, notices, rows, tasks, skipped = {}, [], [], [], []
    for name in PROJECTS:
        try:
            row, (license_path, notice), evidence = task(name, upstreams)
            demonstration, result = project(row, out, renderer, prefixes.get(name))
            notice_file = f'{name}-{license_path}'
            helpers.write(out / notice_file, notice.encode())
            notices.append({**row['provenance'][0], 'path': license_path, 'runs_copy': f'{BASE}/{notice_file}',
                            'sha256': helpers.digest(notice.encode())})
            reports[name] = {**result, **evidence}
            rows.append(demonstration)
            tasks.append(row)
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            skipped.append({'repository': name, 'error': str(exc)})
    if not rows:
        raise ValueError(skipped)
    data = b''.join(helpers.dump(row).encode() + b'\n' for row in rows)
    helpers.write(out / 'train.jsonl', data)
    helpers.write(out / 'tasks.private.jsonl', b''.join(helpers.dump(row).encode() + b'\n' for row in tasks))
    interactive = [{**task, 'id': task['id'] + '/interactive', 'task_mode': 'repo_transform_cli'} for task in tasks]
    exercises = b''.join(helpers.dump(row).encode() + b'\n' for row in interactive)
    exercise_path = out / 'interactive-train.jsonl'
    helpers.write(exercise_path, exercises)
    learner = verify_interactive(exercise_path, out / 'artifacts', renderer, rows)
    report = {'exports': {'teacher': helpers.digest(data), 'interactive': helpers.digest(exercises)},
              'interactive_rows': len(interactive), 'interactive_replays': learner, 'train_rows': len(rows), 'native_replays': 2,
              'projects': reports, 'supporting_notices': notices, 'skipped': skipped}
    shard = f'{BASE}/train.jsonl'
    exercise_shard = f'{BASE}/{exercise_path.name}'
    registry = {'inventory_entry': {'id': BASE, 'operator': 'transpile', 'evidence': 'development_model',
                                    'path': f'{BASE}/report.json', 'rows': [shard, exercise_shard],
                                    'row_sha256': {shard: ['exports', 'teacher'], exercise_shard: ['exports', 'interactive']},
                                    'select': ['exports', 'train_rows', 'interactive_rows', 'interactive_replays',
                                               'native_replays', 'supporting_notices'],
                                    'supporting_notices': notices},
                'sources': [{'path': shard, 'inventory': BASE, 'pool': 'likelihood_rl_sources', 'privileged_trace': True},
                            {'path': exercise_shard, 'inventory': BASE, 'pool': 'visual_loop_sources'}]}
    for name, value in [('report.json', report), ('registry.json', registry)]:
        helpers.write(out / name, (json.dumps(value, indent=2, sort_keys=True) + '\n').encode())
    print(helpers.dump({'rows': len(rows), 'skipped': skipped, 'sha256': report['exports']['teacher']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / BASE)
    parser.add_argument('--upstreams', type=Path, default=ROOT / 'tmp' / BASE)
    parser.add_argument('--authored-only', action='store_true', help='Omit the archived student actions.')
    args = parser.parse_args()
    prefixes = {} if args.authored_only else json.loads((HERE / 'visible-prefixes.json').read_bytes())
    export(args.out, args.upstreams, prefixes)
