import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import farm

class FarmTest(unittest.TestCase):
    def test_missing_runtime_is_recorded_and_resumable(self):
        case = dict(farm.CASES[0])
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(farm.shutil, 'which', return_value=None):
                result = farm.execute(case, Path(tmp) / 'cache', Path(tmp) / 'out')
            self.assertEqual(result['status'], 'unavailable')
            self.assertIn('missing executable', result['error'])
            self.assertEqual(json.loads((Path(tmp) / 'out' / (case['id'] + '.json')).read_text()), result)

    def test_verified_result_is_reused_but_changed_case_is_not(self):
        case = dict(farm.CASES[0])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'
            out.mkdir()
            digest = farm.hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
            (out / (case['id'] + '.json')).write_text(json.dumps({'case_hash': digest, 'status': 'verified'}))
            with patch.object(farm.shutil, 'which', return_value=None):
                self.assertEqual(farm.execute(case, Path(tmp), out)['status'], 'verified')
                case['revision'] = 'changed'
                self.assertEqual(farm.execute(case, Path(tmp), out)['status'], 'unavailable')

    def test_no_alien_benchmark_languages(self):
        held_out = {'uxntal', 'uiua', 'icon', 'rexx', 'snobol4', 'stackflux', 'termrule', 'gridflow'}
        self.assertFalse(held_out & {c['language'] for c in farm.CASES})

if __name__ == '__main__':
    unittest.main()
