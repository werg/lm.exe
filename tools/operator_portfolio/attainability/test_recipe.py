"""Exercise the phase selector through the ordinary Stage 17 source loader."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from recipe import match_observation, phase_config
from tinker_js.multimodal_stage17 import load_weighted_sft_pool


class SourceSelectionTest(unittest.TestCase):
    def source(self, rows):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        shard = Path(directory.name) / 'source.jsonl'
        raw = ''.join(json.dumps(row) + '\n' for row in rows).encode()
        shard.write_bytes(raw)
        return {'path': str(shard), 'sha256': hashlib.sha256(raw).hexdigest(), 'name': 'course', 'required': True}

    def test_explicit_selection_cannot_opt_in_to_evaluation_or_failed_rows(self):
        source = self.source([
            {'id': 'train', 'split': 'train', 'passed': True},
            {'id': 'held', 'split': 'heldout', 'passed': True},
            {'id': 'masked', 'split': 'train', 'metadata': {'partition': 'hidden'}},
            {'id': 'failed', 'split': 'train', 'passed': False},
            {'id': 'unknown'},
        ])
        config = {**source, 'allow_non_train': True, 'allow_failed': True}
        eligible = load_weighted_sft_pool([{**config, 'training_row_ids': ['train']}], allow_non_train=True)
        self.assertEqual([row['id'] for row in eligible], ['train'])
        for excluded in ('held', 'masked', 'failed', 'unknown', 'absent'):
            with self.subTest(row=excluded), self.assertRaisesRegex(ValueError, 'missing or ineligible'):
                load_weighted_sft_pool([{**config, 'training_row_ids': ['train', excluded]}], allow_non_train=True)

    def test_exact_selection_rejects_duplicate_rows_and_subsampling(self):
        source = self.source([{'id': 'a', 'split': 'train'}, {'id': 'a', 'split': 'train'}])
        with self.assertRaisesRegex(ValueError, 'duplicate selected'):
            load_weighted_sft_pool([{**source, 'training_row_ids': ['a']}])
        with self.assertRaisesRegex(ValueError, 'distinct row IDs'):
            load_weighted_sft_pool([{**source, 'training_row_ids': ['a', 'a']}])
        with self.assertRaisesRegex(ValueError, 'cannot be downsampled or deduplicated'):
            load_weighted_sft_pool([{**source, 'training_row_ids': ['a'], 'max_rows': 1}])

    def test_same_phase_ids_reach_sft_and_original_rl_pool(self):
        rows = [dict(id=identifier, split='train', verifier={}) for identifier in ('short', 'full', 'other')]
        source = self.source(rows)
        source_name = 'existing/train.jsonl'
        sources = {source_name: {'config': source, 'pool': 'single_turn_sources'}}
        by_id = {row['id']: (source_name, row) for row in rows}
        for kind, pool in [('sft', 'sft_sources'), ('rl', 'single_turn_sources')]:
            with self.subTest(trainer=kind):
                options = phase_config(sources, by_id, ['short', 'full'], kind=kind, phase='effects',
                                       out=Path('/unused'), steps=2, initial_checkpoint=None)
                self.assertEqual([row['id'] for row in load_weighted_sft_pool(options[pool])], ['short', 'full'])
                self.assertEqual(options[pool][0]['path'], source['path'])

    def test_different_artifact_cannot_supply_same_input_anchor(self):
        artifact = {'binary_sha256': 'shared', 'argv': ['first']}
        views = {name: {'id': name, 'artifact': dict(artifact)} for name in ('returns', 'effects', 'full')}
        self.assertEqual(match_observation({('pair', 'fixture'): views})[0]['full'], 'full')
        views['full']['artifact']['argv'] = ['second']
        with self.assertRaisesRegex(ValueError, 'different artifacts'):
            match_observation({('pair', 'fixture'): views})


if __name__ == '__main__':
    unittest.main()
