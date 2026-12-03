"""Replay published BFCL examples through the local adapter and official scoring, without a GPU."""
import unittest
from unittest.mock import patch

import run


class RunnerTest(unittest.TestCase):
    def test_official_replay(self):
        from secondchance.data import Checkpoint
        from secondchance.envs import bfcl_run
        from secondchance.scoring.score import score_bfcl

        classes = {'complete_recovery': 'ACCEPTED_COMPLETE_REPAIR', 'correction_only': 'ACCEPTED_CORRECTION_ONLY',
                   'rejected': 'REJECTED', 'held': 'HELD_UNCERTAIN'}
        examples = run.read(run.SC / 'tests/fixtures/recorded_runs.json')
        cases = [f for f in examples if f['environment'] == 'bfcl']
        self.assertTrue(cases)
        for case in cases:
            with self.subTest(run_id=case['run_id']):
                messages = iter(m for m in case['messages_after_cut'] if m['role'] == 'assistant')

                def recorded(route, payload):
                    if route == '/apply-template':
                        return {'prompt': 'stored turn'}
                    if route == '/tokenize':
                        return {'tokens': [1]}
                    self.assertEqual(route, '/v1/chat/completions')
                    m = next(messages)
                    actions = [{'id': t['id'], 'function': {'name': t['name'], 'arguments': t['arguments']}}
                               for t in m.get('tool_calls') or []]
                    return {'choices': [{'message': {'content': m.get('content'), 'tool_calls': actions},
                                         'finish_reason': 'tool_calls' if actions else 'stop'}], 'usage': {}}

                ck = Checkpoint(case['checkpoint_id'])
                with patch.object(run, 'api', recorded):
                    rec = bfcl_run.run(ck, case['condition'], 'local', single_tool_call=case['single_tool_call'],
                                       completion=run.LocalChat(16384))
                actual = score_bfcl(rec, ck)
                expected = dict(case['expected'])
                expected['recovery_class'] = classes[expected['recovery_class']]
                self.assertEqual({k: actual[k] for k in expected}, expected)
        print(f'Replayed and scored {len(cases)} published BFCL runs.')

    def test_context_guard(self):
        with patch.object(run, 'api', side_effect=[{'prompt': 'test'}, {'tokens': [1, 2, 3]}]) as api:
            with self.assertRaisesRegex(RuntimeError, 'output allowance'):
                run.LocalChat(4)([], [], 'local', 0, 0, 2)
            self.assertEqual(api.call_count, 2)

    def test_paired_unknown(self):
        rows = [dict(size='4B', condition='U', checkpoint=str(i), precision=p, corrected=v, task=False, complete=False)
                for p, values in [('FP16', (True, None, False)), ('Q4', (False, True, True))]
                for i, v in enumerate(values)]
        first = next(run.paired_changes(rows))
        self.assertEqual((first['known'], first['fp16_only'], first['quant_only'], first['delta_pp']), (2, 1, 1, 0))

if __name__ == '__main__':
    unittest.main()
