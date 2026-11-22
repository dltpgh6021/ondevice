"""Offline matrix test with real tasks, warm-ups, checkpoint validation and report replay."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import team_h3_precision as team
from src.client import LlamaCppClient
from src.tasks import stable_hash


class FakeServer(LlamaCppClient):
    def __init__(self, complete):
        super().__init__('http://localhost', 'local')
        self.complete = complete

    def get_server_properties(self):
        return {'build_info': 'test', 'chat_template': 'test-template', 'total_slots': 1,
                'default_generation_settings': {'n_ctx': 8192, 'params': {}}}

    def _request_json(self, request):
        data = json.loads(request.data)
        return {'prompt': json.dumps(data['messages'])}

    def chat(self, messages, tools):
        finish = {'action': {'type': 'finish', 'answer': 'done'}}
        if not self.complete or tools[0]['function']['name'] == 'warmup_ping':
            return finish
        for message in reversed(messages):
            if message['role'] != 'tool':
                continue
            state = json.loads(message['content'])
            if 'lines' in state:
                break
        for menu in state['lines']:
            best = max((o for o in menu['offers'] if o['price'] <= menu['budget']), key=lambda o: o['rating'])
            if menu['saved_offer'] != best:
                return {'action': {'type': 'tool_call', 'name': 'save_offer',
                                   'arguments': {'line': menu['line'], 'offer': best['offer']}}}
        return finish


class TeamPrecisionTests(unittest.TestCase):
    def test_six_cells_restore_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            series = {'protocol': team.protocol_stamp(), 'hardware': {}, 'manifests': {}}
            manifests = {}
            for family in team.SOURCES:
                files = [{'path': str(root/(family+'-'+label)), 'quantization': kind,
                          'sha256': team.SOURCES[family][3] if label == 'FP16' else family+label}
                         for label, kind in team.TYPES.items()]
                manifest = {'source_model': files[0], 'variants': files}
                manifests[family] = manifest
                series['manifests'][family] = stable_hash(manifest)
                team.save(root/f'{family}_manifest.json', manifest)
            team.save(root/'series.json', series)

            @contextlib.contextmanager
            def serve(binary, path, log):
                yield FakeServer(path.name.endswith('FP16'))

            with patch.object(team, 'server', side_effect=serve) as launches:
                for family, manifest in manifests.items():
                    for label, model in team.variants(family, manifest).items():
                        team.run_cell(root, family, label, model, root/'unused', series)
                        team.run_cell(root, family, label, model, root/'unused', series)
                self.assertEqual(launches.call_count, 6)
            team.export(root)
            with (root/'summary.csv').open(encoding='utf-8-sig', newline='') as f:
                cells = list(csv.DictReader(f))
            self.assertEqual(len(cells), 12)
            for cell in cells:
                solved = cell['precision'] == 'FP16'
                self.assertEqual(int(cell['order_correct']), 12 if solved else 0)
                self.assertEqual(int(cell['first_save_correct_lines']), 36 if solved else 0)
                self.assertEqual(int(cell['line0_correct']), 12 if solved or cell['condition']=='normal_restart' else 0)
            pairs = team.load(root/'paired.json')
            self.assertEqual(len(pairs), 2*2*2*len(team.METRICS))
            for record in pairs:
                if record['condition']=='error_restart' and record['metric']=='line0_correct':
                    self.assertEqual(len(record['worsened_orders']), 12)
                    self.assertEqual(record['improved_orders'], [])
            cell = root/'granite-Q4'/'trials.jsonl'
            cell.write_bytes(cell.read_bytes().splitlines(keepends=True)[0])
            with self.assertRaises(ValueError):
                team.export(root)

    def test_wrong_model_and_missing_checkpoint_are_rejected(self):
        source = {'quantization': 'F16', 'sha256': team.SOURCES['qwen'][3]}
        with self.assertRaises(ValueError):
            team.variants('granite', {'source_model': source, 'variants': []})
        client = FakeServer(False)
        with patch.object(client, '_request_json', return_value={'prompt': 'no tool history'}):
            with self.assertRaises(ValueError):
                team.check_report_visibility(client)
