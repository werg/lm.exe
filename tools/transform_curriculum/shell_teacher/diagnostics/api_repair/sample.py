"""Capture the frozen student's visible prefix without updating model weights."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from default_repair import HERE, ROOT, Renderer, scrub_test, task
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.writing_packet import install_prompt

sys.path.insert(0, str(HERE.parents[2]))
from agent_teacher import prompt_for, recorded_sample, visible_prefix


def main():
    import tinker
    from tinker_js.spec_to_exec import _read_tinker_api_key

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/api-default-repair/samples')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gate = json.loads((ROOT / 'runs/eval-v17-tier3c-final-canary-gate/canary_gate.json').read_bytes())
    os.environ['TINKER_API_KEY'] = _read_tinker_api_key()
    sampler = tinker.ServiceClient().create_sampling_client(model_path=gate['checkpoint']).result(timeout=90)
    render = Renderer()
    prefix = visible_prefix(render.renderer, 0)
    for name in ('normalize-path', 'indent-string'):
        row, _, _ = task(name, ROOT / 'tmp/api-default-repair')
        samples = []
        with tempfile.TemporaryDirectory() as work, create_interactive_env(
            row, artifact_dir=Path(work), repo_store=args.out / 'artifacts', max_turns=32, obs_role='tool',
        ) as env:
            install_prompt(env, row, 'incremental')
            for i in range(5):
                rendered = prompt_for(render.renderer, env, 0, prefix)
                path = args.out / f'{name}-{i}.private.json'
                captured = recorded_sample(path, sampler, render.renderer, rendered, 900, prefix, 19 + i)
                result = env.step(captured['visible'])
                public = result.tool_name == 'repo.run_test' and result.is_tool_call
                samples.append({'visible': captured['visible'], 'prompt_sha256': captured['prompt_sha256'],
                                'tokens': captured['tokens'], 'stop_reason': captured['stop_reason'],
                                'tool': result.tool_name, 'ok': (result.tool_result or {}).get('ok'),
                                'native_failure': public and result.tool_result.get('reason') == 'semantic_mismatch'})
                if public:
                    scrub_test(env)
                if not result.is_tool_call or result.tool_name not in ('repo.read', 'repo.atlas', 'repo.run_test') or samples[-1]['native_failure']:
                    break
        (args.out / f'{name}.json').write_text(json.dumps({'model': gate['model'], 'checkpoint': gate['checkpoint'],
                                                          'samples': samples}, indent=2) + '\n')
        print(name, [(item['tool'], item['native_failure']) for item in samples], flush=True)


if __name__ == '__main__':
    main()
