"""Team h3 development comparison: six GGUF cells with one common task protocol."""
import argparse
import contextlib
import csv
import io
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_phase2_current_menu import CONDITIONS, METRICS, MODE, score_rows, totals
from scripts.phase2 import fingerprint, read_runs
from src.agent import run_agent
from src.client import LlamaCppClient
from src.experiment import sha256_file
from src.recovery_diagnostic import ValidationProbe
from src.run_preparation import prepare_run
from src.tasks import stable_hash

PROTOCOL = 'team-gguf-h3-supplied-v1'
SOURCES = {
    'granite': ('ibm-granite/granite-4.0-micro-GGUF', 'a414ee41e8997e9721e88c47c7268a9212637a7a',
                'granite-4.0-micro-f16.gguf', '241fe72f44f615e25cec6ac4851ed8d2337f4a6223ba29a49d193165dc7542c4'),
    'qwen': ('unsloth/Qwen3-4B-Instruct-2507-GGUF', '3325f405027441dd81d27cc87479e6d60656fc92',
             'Qwen3-4B-Instruct-2507-F16.gguf', '336228a2810f17724ecd6e9e2e40e8381eee81e886316fee311ade2899c31030'),
}
TYPES = {'FP16': 'F16', 'Q8': 'Q8_0', 'Q4': 'Q4_K_M'}
PORT = 18088
FLAGS = ['--alias', 'local', '--jinja', '--reasoning', 'off', '--host', '127.0.0.1', '--port', str(PORT),
         '--ctx-size', '8192', '--parallel', '1', '--batch-size', '512', '--ubatch-size', '128',
         '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--flash-attn', 'off', '--n-gpu-layers', '99']


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def output(*argv):
    return subprocess.check_output(argv, text=True, encoding='utf-8', errors='replace',
                                   stderr=subprocess.STDOUT).strip()


def tasks():
    for i in range(12):
        for condition in CONDITIONS[::1 if i % 2 == 0 else -1]:
            yield ValidationProbe(i, condition, MODE)


def protocol_stamp():
    inputs = []
    for env in tasks():
        messages, _ = env.prepare_condition(env.task(), env.condition)
        inputs.append((env.base, env.condition, messages, env.snapshot(), env.tool_definitions()))
    files = ['scripts/team_h3_precision.py', 'scripts/check_phase2_current_menu.py',
             'scripts/diagnose_phase2_recovery.py', 'src/recovery_diagnostic.py']
    return {'name': PROTOCOL, 'inputs': stable_hash(inputs), 'core': fingerprint(),
            'scripts': stable_hash({n: (ROOT/n).read_text(encoding='utf-8') for n in files})}


@contextlib.contextmanager
def exclusive(directory):
    import fcntl  # Linux/WSL only; offline report also works on Windows.
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.team.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Already in use: {directory}')
        yield


def source_url(family):
    repo, revision, filename, _ = SOURCES[family]
    return f'https://huggingface.co/{repo}/resolve/{revision}/{filename}'


def variants(family, manifest):
    source = manifest['source_model']
    if source['sha256'] != SOURCES[family][3] or source['quantization'] != 'F16':
        raise ValueError(f'{family}: wrong FP16 source')
    models = {'FP16': source}
    for label in ('Q8', 'Q4'):
        matches = [v for v in manifest['variants'] if v['quantization'] == TYPES[label]]
        if len(matches) != 1:
            raise ValueError(f'{family}: expected one {TYPES[label]} variant')
        models[label] = matches[0]
    if len({v['sha256'] for v in models.values()}) != 3:
        raise ValueError('Model hashes must distinguish all three precisions')
    return models


def prepare_family(family, directory, bindir):
    directory.mkdir(parents=True, exist_ok=True)
    ready = directory/'manifest.json'
    if ready.exists():
        manifest = load(ready)
        if any(sha256_file(v['path']) != v['sha256'] for v in variants(family, manifest).values()):
            raise ValueError(f'Changed or missing model in {ready}; preserve it and prepare a fresh model directory')
        return manifest
    _, _, filename, digest = SOURCES[family]
    path = Path(os.environ.get(f'{family.upper()}_F16', directory/filename)).expanduser().resolve()
    if not path.exists():
        if os.environ.get(f'{family.upper()}_F16'):
            raise FileNotFoundError(path)
        partial = directory/(filename+'.part')
        subprocess.run(['curl', '-fL', '--retry', '3', '-C', '-', '-o', str(partial), source_url(family)], check=True)
        if sha256_file(partial) != digest:
            raise ValueError(f'Incomplete or wrong download: {partial}')
        partial.rename(path)
    if sha256_file(path) != digest:
        raise ValueError(f'Wrong {family} FP16 SHA256: {path}')
    stage = Path(tempfile.mkdtemp(prefix='ptq_', dir=directory))
    subprocess.run([sys.executable, str(ROOT/'scripts/quantize_models.py'), '--source', str(path),
                    '--source-label', family+'-FP16', '--output-dir', str(stage),
                    '--quantizer', str(bindir/'llama-quantize'), '--llama', str(bindir/'llama-server')], check=True)
    manifest = load(stage/'manifest.json')
    variants(family, manifest)
    manifest.update(source_url=source_url(family), quantizer_sha256=sha256_file(bindir/'llama-quantize'))
    save(ready, manifest)
    return manifest


@contextlib.contextmanager
def server(binary, path, log):
    # Fail before launch if another process is already listening.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', PORT))
        probe.listen(1)
    argv = [str(binary), '-m', str(path), *FLAGS]
    with log.open('xb') as stream:
        proc = subprocess.Popen(argv, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'},
                                stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=3) as response:
                        if json.load(response).get('status') == 'ok':
                            break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f'Server failed to load; inspect {log}')
            client = LlamaCppClient(f'http://127.0.0.1:{PORT}', 'local', accept_plain_call=True)
            props = client.get_server_properties()
            if proc.poll() is not None or Path(props.get('model_path') or '').resolve() != path:
                raise RuntimeError('Unexpected server/model on the experiment port')
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def check_report_visibility(client):
    """Check that both checkpoint reports reach the native model template."""
    hashes = {}
    for condition in CONDITIONS:
        env = ValidationProbe(0, condition, MODE)
        messages, _ = env.prepare_condition(env.task(), condition)
        body = {'messages': messages, 'tools': env.tool_definitions(), 'add_generation_prompt': True,
                **client.request_settings()}
        request = urllib.request.Request(client.base_url+'/apply-template',
                                         data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        prompt = client._request_json(request).get('prompt', '')
        if ('saved_selections_only' not in prompt or env.saved[0] not in prompt
                or ('budget_exceeded' in prompt) != (condition == 'error_restart')):
            raise ValueError(f'{condition}: checkpoint facts missing from rendered prompt')
        hashes[condition] = stable_hash(prompt)
    return hashes


def run_cell(root, family, precision, variant, binary, series):
    dest = root/f'{family}-{precision}'
    if dest.exists():
        read_cell(root, family, precision, variant, series)
        print(f'Already verified: {dest.name}', flush=True)
        return
    stage = Path(tempfile.mkdtemp(prefix=f'partial_{dest.name}_', dir=root))
    path = Path(variant['path']).resolve()
    print(f'Loading {dest.name}; log: {stage}/server.log', flush=True)
    with server(binary, path, stage/'server.log') as client:
        prepared = prepare_run(client, expected_context_size=8192, warmup_requests=2,
                               settings_lock_path=root/f'{family}_settings.json',
                               report_path=stage/'preflight.json', hardware=series['hardware'])
        render_hashes = check_report_visibility(client)
        with (stage/'trials.jsonl').open('x', encoding='utf-8') as stream:
            for i, env in enumerate(tasks(), 1):
                trace = run_agent(env.task(), client, env, condition=env.condition,
                                  max_calls=8, replay_rejected_output=False)
                row = {'base': env.base, 'condition': env.condition, 'trace': trace}
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stream.flush()
                if trace['runtime_error']:
                    raise RuntimeError(f"{trace['runtime_error']}; preserved {stage}")
                print(f'[{dest.name} {i}/24] {env.base} {env.condition} order={env.check_success()}', flush=True)
    score_rows(read_runs(stage/'trials.jsonl'), ValidationProbe)
    save(stage/'cell.json', {'family': family, 'precision': precision, 'model_hash': variant['sha256'],
                             'series_hash': stable_hash(series), 'trials_hash': sha256_file(stage/'trials.jsonl'),
                             'settings_hash': prepared['settings_lock_sha256'], 'checkpoint_prompts': render_hashes})
    stage.rename(dest)


def read_cell(root, family, precision, variant, series):
    directory = root/f'{family}-{precision}'
    cell = load(directory/'cell.json')
    settings = load(root/f'{family}_settings.json')
    preflight = load(directory/'preflight.json')
    if (cell['family'] != family or cell['precision'] != precision or cell['model_hash'] != variant['sha256']
            or cell['series_hash'] != stable_hash(series) or cell['trials_hash'] != sha256_file(directory/'trials.jsonl')
            or cell['settings_hash'] != stable_hash(settings['configuration'])
            or preflight['status'] != 'ready' or stable_hash(preflight['configuration']) != cell['settings_hash']
            or settings['configuration_sha256'] != cell['settings_hash']):
        raise ValueError(f'Cell identity, settings or file hash differs: {directory}')
    return score_rows(read_runs(directory/'trials.jsonl'), ValidationProbe)


def summarize(all_scores):
    cells, paired = [], []
    for family in SOURCES:
        baseline = all_scores[family, 'FP16']
        for precision in TYPES:
            scores = all_scores[family, precision]
            for condition in CONDITIONS:
                cells.append({'family': family, 'precision': precision, 'condition': condition,
                              'n_orders': 12, 'n_bundle_lines': 36, **totals(scores, condition)})
                if precision == 'FP16':
                    continue
                for metric in METRICS:
                    keys = sorted(k for k in scores if k[1] == condition)
                    differences = [(base, int(scores[base, c][metric]) - int(baseline[base, c][metric]))
                                   for base, c in keys]
                    paired.append({'family': family, 'precision': precision, 'condition': condition,
                                   'metric': metric, 'delta_count': sum(d for _, d in differences),
                                   'improved_orders': [b for b, d in differences if d > 0],
                                   'worsened_orders': [b for b, d in differences if d < 0]})
    return cells, paired


def export(root):
    series = load(root/'series.json')
    if series['protocol'] != protocol_stamp():
        raise ValueError('Use the same experimental code to replay this series')
    scores = {}
    for family in SOURCES:
        manifest = load(root/f'{family}_manifest.json')
        if stable_hash(manifest) != series['manifests'][family]:
            raise ValueError('Series manifest changed')
        for label, v in variants(family, manifest).items():
            scores[family, label] = read_cell(root, family, label, v, series)
    cells, paired = summarize(scores)
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=list(cells[0]))
    writer.writeheader()
    writer.writerows(cells)
    tmp = root/'summary.csv.tmp'
    tmp.write_bytes(text.getvalue().encode('utf-8-sig'))
    tmp.replace(root/'summary.csv')
    save(root/'paired.json', paired)
    print('family precision condition | line0/12 first_choice/36 final_choices/36 full_order/12')
    for c in cells:
        print(c['family'], c['precision'], c['condition'], '|', c['line0_correct'],
              c['first_save_correct_lines'], c['bundle_correct_lines'], c['order_correct'])
    print('Verified 144 trials. See summary.csv and paired.json.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=('plan', 'prepare', 'run', 'report'))
    ap.add_argument('--out', type=Path)
    ap.add_argument('--models', type=Path, default=ROOT/'models/team_h3')
    ap.add_argument('--bin', type=Path, default=Path.home()/'llama.cpp/build/bin')
    a = ap.parse_args()
    if a.command == 'plan':
        print('2 models x 3 precisions x 12 scenarios x 2 restarts = 144 h3 trials.')
        for f in SOURCES:
            print(f, source_url(f), SOURCES[f][3])
        return
    if a.command in ('run', 'report') and not a.out:
        ap.error('--out is required')
    if a.command == 'report':
        export(a.out)
        return
    bindir, models = a.bin.resolve(), a.models.resolve()
    binary = bindir/'llama-server'
    for name in ('llama-server','llama-quantize'):
        if not os.access(bindir/name, os.X_OK):
            raise FileNotFoundError(bindir/name)
    with exclusive(models):
        manifests = {f: prepare_family(f, models/f, bindir) for f in SOURCES}
        if a.command == 'prepare':
            print('Both FP16 sources and four direct PTQ variants verified.')
            return
        root = a.out.resolve()
        with exclusive(root):
            series = {'protocol': protocol_stamp(), 'project_commit': output('git', '-C', str(ROOT), 'rev-parse', 'HEAD'),
                      'hardware': {'hostname': platform.node(), 'platform': platform.platform(),
                                   'machine': platform.machine(), 'processor': platform.processor(),
                                   'gpu': output('nvidia-smi','--query-gpu=index,name,uuid,driver_version,memory.total','--format=csv,noheader')},
                      'python': sys.version, 'server_sha256': sha256_file(binary),
                      'server_version': output(str(binary), '--version'), 'server_flags': FLAGS,
                      'cuda_visible_devices': '0', 'manifests': {f: stable_hash(m) for f,m in manifests.items()}}
            series_path = root/'series.json'
            if series_path.exists() and load(series_path) != series:
                raise ValueError('Series settings changed. Restore the original configuration or use a new output folder.')
            save(series_path, series)
            for family, manifest in manifests.items():
                save(root/f'{family}_manifest.json', manifest)
                for label, variant in variants(family, manifest).items():
                    run_cell(root, family, label, variant, binary, series)
            export(root)


if __name__ == '__main__':
    main()
