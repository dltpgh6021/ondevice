"""SecondChance BFCL on local Qwen3 GGUF. Run setup.sh first. Linux/WSL."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work'
SC = Path(os.environ.get('SC_CHECKOUT', WORK / 'secondchance')).resolve()
REV = '15425f09bd72b43b53c6d44d7c8f159be82680a4'
MODELS = {
    '4B': ('2f3b082b1356a6123f7ed71e65aea340da25d53c', '086aef7ff71d2463d3eaf333b9df7f90914957cb3d78cb46dfd642425bbe4674'),
    '1.7B': ('daeb8e2d528a760970442092f6bf1e55c3b659eb', 'f116fb8bb3237b7ee6acb2ea5058f4459ec6eb83f9bdbc890035935d45086a72'),
    '0.6B': ('f09dee1daf2a1a106ee5dde7615ff40a3c489d93', 'ab9004daf660cd6a6ba1c07556e74fcceb2b756063ccce3f9c69d3a637b361cc'),
}
TYPES = {'FP16': 'f16', 'Q8': 'Q8_0', 'Q4': 'Q4_K_M'}
PORT = 18132
BASE = f'http://127.0.0.1:{PORT}'
CONDITIONS = ('U', 'PA')
PILOT = ('bfcl-001', 'bfcl-002', 'bfcl-005', 'bfcl-006', 'bfcl-007', 'bfcl-008')
sys.path.insert(0, str(SC))
os.environ['SECONDCHANCE_HOME'] = str(SC)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def output(*cmd):
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()


def setup_check():
    from importlib.metadata import version
    if output('git', '-C', str(SC), 'rev-parse', 'HEAD') != REV or output(
            'git', '-C', str(SC), 'status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Unexpected or modified SecondChance checkout')
    if version('bfcl-eval') != '2026.3.23' or version('mpmath') != '1.3.0':
        raise ValueError('Run setup.sh to install pinned dependencies')


def design(split):
    from secondchance.data import Checkpoint, index
    eligible = [Checkpoint(cid) for cid, row in sorted(index().items())
                if row['environment'] == 'bfcl' and row['fixability'] == 'demonstrated']
    eligible_ids = {ck.id for ck in eligible}
    if not set(PILOT) <= eligible_ids:
        raise ValueError('Pilot data changed')
    if split == 'pilot':
        return list(PILOT)
    # BFCL categories sometimes use variants of the same numbered base scenario.
    seen = {ck.task_id.rsplit('_', 1)[1] for ck in eligible if ck.id in PILOT}
    selected = []
    for ck in eligible:
        key = ck.task_id.rsplit('_', 1)[1]
        if key not in seen:
            selected.append(ck.id)
            seen.add(key)
    return selected


def verify(ids):
    from secondchance.data import Checkpoint
    from secondchance.envs import bfcl_run  # initializes official replay safeguards
    for cid in ids:
        ck = Checkpoint(cid)
        if not (bfcl_run.B.restore_checkpoint(ck)[2]['ok'] and ck.assistance('PA') and not ck.assistance('U')):
            raise ValueError(f'Invalid checkpoint or help condition: {cid}')


def model_file(size, precision, bindir):
    revision, expected = MODELS[size]
    folder = WORK / 'models' / size
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / f'Qwen3-{size}-f16.gguf'
    url = f'https://huggingface.co/ggml-org/Qwen3-{size}-GGUF/resolve/{revision}/{source.name}'
    if not source.exists():
        partial = source.with_suffix('.download')
        subprocess.run(['curl', '-fL', '--retry', '3', '-C', '-', '-o', str(partial), url], check=True)
        if digest(partial) != expected:
            raise ValueError(f'Wrong FP16 download: {partial}')
        partial.rename(source)
    if digest(source) != expected:
        raise ValueError(f'Wrong original FP16 file: {source}')
    if precision == 'FP16':
        return source, {'source_url': url, 'source_sha256': expected, 'sha256': expected}
    quant = bindir / 'llama-quantize'
    target = folder / f'Qwen3-{size}-{TYPES[precision]}.gguf'
    meta = target.with_suffix('.json')
    info = {'source_url': url, 'source_sha256': expected, 'type': TYPES[precision], 'quantizer_sha256': digest(quant)}
    if meta.exists():
        if read(meta) != {**info, 'sha256': digest(target)}:
            raise ValueError(f'Quantized file or quantizer changed: {target}')
    else:
        partial = target.with_suffix('.partial')
        subprocess.run([str(quant), str(source), str(partial), TYPES[precision]], check=True)
        info['sha256'] = digest(partial)
        partial.replace(target)
        save(meta, info)
    return target, read(meta)


def api(route, payload=None):
    req = urllib.request.Request(BASE + route, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=180) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'{route}: HTTP {e.code}: {e.read().decode(errors="replace")[:1200]}') from e


@contextlib.contextmanager
def server(binary, model, log, flags):
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', PORT))
    with log.open('x') as stream:
        proc = subprocess.Popen([str(binary), '-m', str(model), *flags], stdout=stream, stderr=subprocess.STDOUT,
                                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'})
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f'Server exited. See {log}')
                try:
                    if api('/health').get('status') == 'ok':
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f'Server readiness timeout: {log}')
            props = api('/props')
            if Path(props.get('model_path', '')).resolve() != model or proc.poll() is not None:
                raise RuntimeError('Unexpected model or server on experiment port')
            yield props
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


class LocalChat:
    """Adapter for the official runner's completion hook, with explicit context checks."""
    def __init__(self, ctx):
        self.ctx = ctx
        self.usage = []

    def __call__(self, messages, tools, model, temperature, seed, max_tokens):
        template = {'messages': messages, 'tools': tools, 'chat_template_kwargs': {'enable_thinking': False}}
        prompt = api('/apply-template', {**template, 'add_generation_prompt': True})['prompt']
        tokens = api('/tokenize', {'content': prompt, 'parse_special': True, 'add_special': True})['tokens']
        if len(tokens) + max_tokens > self.ctx:
            raise RuntimeError(f'Input {len(tokens)} + output allowance {max_tokens} > ctx {self.ctx}. '
                               'Keep the full history; use a fresh series with larger SC_CTX.')
        reply = api('/v1/chat/completions', {**template, 'model': model, 'temperature': temperature,
                                            'seed': seed, 'max_tokens': max_tokens, 'cache_prompt': False})
        choice = reply['choices'][0]
        m = choice['message']
        self.usage.append({**reply['usage'], 'finish_reason': choice.get('finish_reason')})
        tools_out = [SimpleNamespace(id=tc['id'], function=SimpleNamespace(**tc['function']))
                     for tc in m.get('tool_calls') or []]
        message = SimpleNamespace(content=m.get('content'), tool_calls=tools_out)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def run_cell(args, ids, folder, bindir, flags, config):
    from secondchance.data import Checkpoint
    from secondchance.envs.bfcl_run import run
    from secondchance.scoring.score import score_bfcl
    size, precision = args.size, args.precision
    path, manifest = model_file(size, precision, bindir)
    cell = folder / f'{size}-{precision}'
    cell.mkdir(exist_ok=True)
    metadata = {**manifest, 'size': size, 'precision': precision, 'file_bytes': path.stat().st_size}
    if (cell/'model.json').exists() and read(cell/'model.json') != metadata:
        raise ValueError('Model changed between attempts')
    save(cell/'model.json', metadata)
    pairs = [(cid, c) for i, cid in enumerate(ids) for c in CONDITIONS[::1 if i % 2 == 0 else -1]]
    pending = [(cid,c) for cid,c in pairs if not (cell/f'{cid}_{c}.json').exists()]
    if not pending:
        return
    attempt = Path(tempfile.mkdtemp(prefix='server_', dir=cell))
    with server(bindir/'llama-server', path, attempt/'server.log', flags) as props:
        save(attempt/'props.json', props)
        ctx = config['ctx']
        if props['default_generation_settings']['n_ctx'] != ctx or props['total_slots'] != 1:
            raise ValueError('Server context or slot count mismatch')
        chat = LocalChat(ctx)
        chat([{'role':'user','content':'Reply OK.'}], [], 'local', 0, 0, 16)
        with (attempt/'device_vram_mib.csv').open('w') as mem:
            with contextlib.ExitStack() as stack:
                monitor = subprocess.Popen(['nvidia-smi','-i','0','--query-gpu=memory.used',
                                            '--format=csv,noheader,nounits','-lms','500'], stdout=mem)
                stack.callback(monitor.wait)
                stack.callback(monitor.terminate)
                for n, (cid, c) in enumerate(pending, 1):
                    print(f'[{size} {precision} {n}/{len(pending)}] {cid} {c}', flush=True)
                    ck = Checkpoint(cid)
                    chat.usage.clear()
                    try:
                        rec = run(ck, c, 'local', temperature=0, seed=0, max_tokens=512, completion=chat)
                    except Exception as exc:
                        save(attempt/'failure.json', {'checkpoint': cid, 'condition': c, 'error': str(exc),
                                                       'completed_responses': chat.usage})
                        raise
                    if rec['status'] not in ('COMPLETED','TURN_STEP_LIMIT'):
                        save(attempt/'incomplete.json', rec)
                        raise ValueError(f"Incomplete environment run: {rec['status']}")
                    score = score_bfcl(rec, ck)
                    save(cell/f'{cid}_{c}.json', {'record':rec, 'score':score, 'usage':chat.usage.copy()})


def paired_changes(rows):
    indexed = {(r['size'], r['precision'], r['condition'], r['checkpoint']): r for r in rows}
    groups = sorted({(r['size'], r['precision'], r['condition']) for r in rows if r['precision'] != 'FP16'})
    for size, precision, condition in groups:
        pairs = [(base, indexed[size, precision, condition, cid])
                 for (s, p, c, cid), base in indexed.items() if (s, p, c) == (size, 'FP16', condition)]
        if not pairs:
            continue
        for metric in ('corrected', 'task', 'complete'):
            known = [(a[metric], b[metric]) for a, b in pairs if None not in (a[metric], b[metric])]
            lost = sum(a and not b for a, b in known)
            gained = sum(b and not a for a, b in known)
            yield dict(size=size, precision=precision, condition=condition, metric=metric,
                       pairs=len(pairs), known=len(known), fp16_only=lost, quant_only=gained,
                       delta_pp=round(100*(gained-lost)/len(known), 2) if known else None)


def report(folder):
    cfg = read(folder/'settings.json')
    expected = [(cid,c) for cid in cfg['ids'] for c in CONDITIONS]
    summary, all_rows = [], []
    for cell in sorted(folder.iterdir()):
        if not cell.is_dir() or not (cell/'model.json').exists():
            continue
        model = read(cell/'model.json')
        rows = []
        for cid,c in expected:
            f = cell/f'{cid}_{c}.json'
            if not f.exists():
                print(f'Incomplete {cell.name}: missing {f.name}. Resume the same cell.')
                break
            data = read(f)
            rec, score = data['record'], data['score']
            if (rec['checkpoint_id'], rec['cond'], rec['status']) not in [
                    (cid,c,'COMPLETED'), (cid,c,'TURN_STEP_LIMIT')]:
                raise ValueError(f'Invalid record: {f}')
            rows.append(dict(size=model['size'], precision=model['precision'], checkpoint=cid, condition=c,
                             corrected=score['corrected_end'], task=score['task_success'],
                             complete=score['recovery_class']=='ACCEPTED_COMPLETE_REPAIR',
                             seconds=rec['wall_seconds'], calls=len(rec['executed_calls']),
                             token_limit_hits=sum(u['finish_reason']=='length' for u in data['usage'])))
        else:
            all_rows.extend(rows)
            samples = [int(s) for f in cell.glob('server_*/device_vram_mib.csv')
                       for s in f.read_text().splitlines() if s.strip().isdigit()]
            for c in CONDITIONS:
                part = [r for r in rows if r['condition']==c]
                total = len(part)
                summary.append(dict(size=model['size'], precision=model['precision'], condition=c, n=total,
                                    corrected=sum(r['corrected'] is True for r in part),
                                    correction_unknown=sum(r['corrected'] is None for r in part),
                                    task_success=sum(r['task'] is True for r in part),
                                    complete=sum(r['complete'] for r in part),
                                    file_gb=round(model['file_bytes']/1e9,3),
                                    peak_device_mib=max(samples) if samples else None,
                                    mean_seconds=round(sum(r['seconds'] for r in part)/total,2),
                                    token_limit_hits=sum(r['token_limit_hits'] for r in part)))
    for name, rows in [('summary',summary),('orders',all_rows),('paired',list(paired_changes(all_rows)))]:
        if rows:
            buf = io.StringIO(newline='')
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            (folder/f'{name}.csv').write_text(buf.getvalue(),encoding='utf-8-sig',newline='')
    for r in summary:
        print(f"{r['size']} {r['precision']} {r['condition']}: corrected {r['corrected']}/{r['n']}, "
              f"task {r['task_success']}/{r['n']}, complete {r['complete']}/{r['n']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['check','run','report'])
    ap.add_argument('--size',choices=MODELS,default='4B')
    ap.add_argument('--precision',choices=TYPES,default='FP16')
    ap.add_argument('--split',choices=['pilot','heldout'],default='pilot')
    ap.add_argument('--out',type=Path)
    args = ap.parse_args()
    results_root = Path(os.environ.get('SC_RESULTS_ROOT', ROOT/'results'))
    folder = (args.out or results_root/args.split).resolve()
    if args.command == 'report':
        return report(folder)
    setup_check()
    ids = design(args.split)
    verify(ids)
    print(f'Restored {len(ids)} {args.split} checkpoints: {",".join(ids)}', flush=True)
    if args.command == 'check':
        return
    import fcntl
    bindir = Path(os.environ.get('BIN', Path.home()/'llama-team-h3/build/bin')).resolve()
    if 'BIN' not in os.environ and not (bindir/'llama-server').exists():
        bindir = Path.home()/'llama.cpp/build/bin'
    binary = bindir/'llama-server'
    ctx = int(os.environ.get('SC_CTX','16384'))
    flags = ['--alias','local','--host','127.0.0.1','--port',str(PORT),'--jinja','--reasoning','off',
             '--parallel','1','--ctx-size',str(ctx),'--batch-size','512','--ubatch-size','128',
             '--cache-type-k','f16','--cache-type-v','f16','--flash-attn','off',
             '--n-gpu-layers',os.environ.get('SC_GPU_LAYERS','20')]
    folder.mkdir(parents=True,exist_ok=True)
    with (WORK/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # CUDA initialization can report transient memory before the actual version lines.
        version_log = output(str(binary), '--version')
        version_lines = [line for line in version_log.splitlines() if line.strip().startswith(('version:', 'built with'))]
        cfg = dict(protocol='secondchance-qwen-bfcl-v1', upstream=REV, runner=digest(Path(__file__)),
                   ids=ids, conditions=list(CONDITIONS), split=args.split, ctx=ctx, max_tokens=512, seed=0,
                   temperature=0, thinking=False, flags=flags, server_sha256=digest(binary),
                   server_version='\n'.join(version_lines) or version_log, python=sys.version,
                   gpu=output('nvidia-smi','-i','0','--query-gpu=name,uuid,driver_version,memory.total',
                              '--format=csv,noheader'))
        if (folder/'settings.json').exists() and read(folder/'settings.json') != cfg:
            raise ValueError('Settings changed. Choose --out with a new path; rerun all compared cells there.')
        save(folder/'settings.json',cfg)
        run_cell(args,ids,folder,bindir,flags,cfg)
        report(folder)


if __name__ == '__main__':
    main()
