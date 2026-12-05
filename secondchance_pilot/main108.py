"""Full Qwen3-4B-Instruct-2507 SecondChance BFCL evaluation on the pilot GPU."""
import argparse
import contextlib
import csv
import io
import json
import os
import socket
import subprocess
import tarfile
import tempfile
import traceback
import urllib.request
from urllib.error import HTTPError, URLError
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import run as pilot
from secondchance.data import Checkpoint, index
from secondchance.envs import bfcl_run
from secondchance.scoring.score import score_bfcl

DIAGNOSTIC = ('bfcl-015', 'bfcl-016')
CONDITIONS = ('PA', 'U')
PRECISIONS = ('FP16', 'Q8', 'Q4')
MODEL = '4B-Instruct-2507'
OUT = pilot.ROOT / 'results' / 'main108'
SOURCE = '336228a2810f17724ecd6e9e2e40e8381eee81e886316fee311ade2899c31030'


def mark(stage, **fields):
    status = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(), **fields)
    pilot.save(OUT/'status.json', status)
    print(stage, fields, flush=True)


def outfile(p, cid, cond):
    return OUT/p/f'{cid}_{cond}.json'


def lock_value(path, value):
    if path.exists() and pilot.read(path) != value:
        raise ValueError(f'Incompatible settings or data in {path}')
    pilot.save(path, value)


def checked(data, ck, cond, restore_hash):
    rec = data['record']
    if (rec['environment'] != 'bfcl' or rec['checkpoint_id'] != ck.id or rec['entry_id'] != ck.task_id
            or rec['cond'] != cond or rec['status'] not in ('COMPLETED', 'TURN_STEP_LIMIT')
            or rec['restore']['state_hash'] != restore_hash or rec['seed'] != 0 or rec['temperature'] != 0
            or rec['assistance']['text'] != ck.assistance(cond) or not isinstance(data['usage'], list)
            or not data['usage']):
        raise ValueError(f'Invalid run: {ck.id} {cond}')
    if score_bfcl(rec, ck) != data['score']:
        raise ValueError(f'Score replay mismatch: {ck.id} {cond}')


def load_design():
    selected = [Checkpoint(cid) for cid,row in sorted(index().items())
                if row['environment']=='bfcl' and row['fixability']=='demonstrated']
    design = {}
    for ck in selected:
        restore = bfcl_run.B.restore_checkpoint(ck)[2]
        if not restore['ok'] or not ck.assistance('PA') or ck.assistance('U'):
            raise ValueError(f'Checkpoint verification failed: {ck.id}')
        design[ck.id] = dict(entry=ck.task_id, restore_hash=restore['state_hash'],
                             diagnostic=ck.id in DIAGNOSTIC)
    if len(design) != 19 or not set(DIAGNOSTIC).issubset(design):
        raise ValueError('Expected 19 pinned BFCL checkpoints including both diagnostic IDs.')
    return design


def seed_records(old, design):
    # Validate all six before importing any. Exact existing records make import idempotent.
    seeds = {}
    for p in PRECISIONS:
        for cid in DIAGNOSTIC:
            data = pilot.read(old/f'{MODEL}-{p}'/f'{cid}_PA.json')
            checked(data, Checkpoint(cid), 'PA', design[cid]['restore_hash'])
            seeds[p,cid] = data
    for (p,cid), data in seeds.items():
        (OUT/p).mkdir(exist_ok=True)
        lock_value(outfile(p,cid,'PA'), data)


def find_models(old):
    paths, manifests = {}, {}
    for p in PRECISIONS:
        cell = old/f'{MODEL}-{p}'
        m = pilot.read(cell/'model.json')
        if (m['size'],m['precision'],m['source_sha256']) != (MODEL,p,SOURCE):
            raise ValueError(f'Unexpected model manifest: {cell}')
        if (p=='FP16' and m['sha256']!=SOURCE) or (p!='FP16' and m['type']!=pilot.TYPES[p]):
            raise ValueError(f'Wrong precision: {cell}')
        explicit = os.environ.get('SC_MODEL_'+p)
        candidates = [Path(explicit).expanduser()] if explicit else [
            Path(pilot.read(f)['model_path']) for f in sorted(cell.glob('server_*/props.json'))]
        for path in dict.fromkeys(candidates):
            if path.is_file() and path.stat().st_size==m['file_bytes'] and pilot.digest(path)==m['sha256']:
                paths[p], manifests[p] = path.resolve(), m
                break
        else:
            raise ValueError(f'Missing matching {p} GGUF. Set SC_MODEL_{p} to the previous model file.')
    return paths, manifests


def historical_memory(old):
    samples = {}
    with (old/'summary.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['size']==MODEL and row['condition']=='PA' and row['peak_device_mib']:
                samples[row['precision']] = int(row['peak_device_mib'])
    return samples


def prepare(previous):
    pilot.setup_check()
    old = previous/'results/sc_pa_night'
    src = pilot.read(old/'settings.json')
    if (src['upstream']!=pilot.REV or src['runner']!=pilot.digest(Path(pilot.__file__))
            or src['protocol']!='sc-pa-diagnostic-v1' or src['ids']!=list(DIAGNOSTIC)
            or src['conditions']!=['PA'] or (src['temperature'],src['seed'],src['thinking'],src['max_tokens'])
            !=(0,0,False,512)):
        raise ValueError('Pilot version/settings mismatch.')
    bindir = Path(os.environ.get('BIN', Path.home()/'llama-team-h3/build/bin')).expanduser()
    if 'BIN' not in os.environ and not (bindir/'llama-server').exists():
        bindir = Path.home()/'llama.cpp/build/bin'
    binary = bindir/'llama-server'
    gpu = pilot.output('nvidia-smi','-i','0','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader')
    if pilot.digest(binary)!=src['server_sha256'] or gpu!=src['gpu']:
        raise ValueError('GPU/driver or llama-server differs from imported runs.')
    design = load_design()
    paths, manifests = find_models(old)
    cfg = dict(protocol='main108-v1', upstream=pilot.REV, runner=src['runner'], main_runner=pilot.digest(Path(__file__)),
               model=MODEL, precision=list(PRECISIONS), conditions=list(CONDITIONS), checkpoints=design,
               manifests=manifests, source_settings=src, inference_socket_timeout_s=900,
               diagnostic_peak_device_mib=historical_memory(old))
    lock_value(OUT/'settings.json',cfg)
    seed_records(old,design)
    for p,cid,c in expected(design):
        path = outfile(p,cid,c)
        if path.exists():
            checked(pilot.read(path),Checkpoint(cid),c,design[cid]['restore_hash'])
    return src, design, paths, binary


def expected(design):
    return [(p,cid,c) for c in CONDITIONS for p in PRECISIONS for cid in design]


@contextlib.contextmanager
def serving(src, binary, path, session):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    flags = list(src['flags'])
    flags[flags.index('--port')+1] = str(port)
    url = f'http://127.0.0.1:{port}'
    original = pilot.api
    def transport(route, payload=None):
        if route != '/v1/chat/completions':
            return original(route,payload)
        req = urllib.request.Request(url+route,data=json.dumps(payload).encode(),
                                     headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=900) as response:
            return json.load(response)
    pilot.save(session/'endpoint.json',dict(url=url,flags=flags,model_path=str(path),reply_timeout_s=900))
    with patch.multiple(pilot,PORT=port,BASE=url,api=transport), pilot.server(binary,path,session/'server.log',flags) as props:
        if props['default_generation_settings']['n_ctx']!=src['ctx'] or props['total_slots']!=1:
            raise ValueError('Unexpected context or slot count')
        pilot.save(session/'props.json',props)
        chat = pilot.LocalChat(src['ctx'])
        chat([{'role':'user','content':'Reply OK.'}],[],'local',0,0,16)
        with (session/'device_vram_mib.csv').open('w') as mem:
            monitor = subprocess.Popen(['nvidia-smi','-i','0','--query-gpu=memory.used',
                                        '--format=csv,noheader,nounits','-lms','500'],stdout=mem)
            try:
                yield chat
            finally:
                if monitor.poll() is None:
                    monitor.terminate()
                monitor.wait()


def run_batches(src, design, paths, binary, retried=None):
    if retried is None:
        retried = set()
    failed = []
    progress = sum(outfile(*k).is_file() for k in expected(design))
    for cond in CONDITIONS:
        for p in PRECISIONS:
            pending = [cid for cid in design if not outfile(p,cid,cond).exists()]
            if not pending:
                continue
            session = Path(tempfile.mkdtemp(prefix='server_'+cond+'_',dir=OUT/p))
            mark('LOADING',precision=p,condition=cond,completed=progress)
            with serving(src,binary,paths[p],session) as chat:
                for cid in pending:
                    mark('RUNNING',precision=p,condition=cond,checkpoint=cid,completed=progress,total=114)
                    ck = Checkpoint(cid)
                    chat.usage.clear()
                    try:
                        rec = bfcl_run.run(ck,cond,'local',temperature=0,seed=0,max_tokens=512,completion=chat)
                        if rec['status'] not in ('COMPLETED','TURN_STEP_LIMIT'):
                            raise RuntimeError(f"Unscored status: {rec['status']}")
                        data = dict(record=rec,score=score_bfcl(rec,ck),usage=list(chat.usage),session=session.name)
                        checked(data,ck,cond,design[cid]['restore_hash'])
                    except Exception as exc:
                        pilot.save(session/f'{cid}_failure.json',dict(error=str(exc),trace=traceback.format_exc(),
                                                                     completed_responses=chat.usage))
                        # Keep per-case overflows out of denominators and finish independent cases.
                        if isinstance(exc,RuntimeError) and ('> ctx ' in str(exc) or 'Unscored status: CONTEXT_STOP' in str(exc)):
                            failed.append((p,cid,cond))
                            continue
                        if isinstance(exc,(TimeoutError,ConnectionError,URLError)) and (p,cid,cond) not in retried:
                            if not isinstance(exc,HTTPError) or exc.code>=500:
                                raise RetryEpisode(p,cid,cond) from exc
                        raise
                    pilot.save(outfile(p,cid,cond),data)
                    progress+=1
            report(design)
    return failed


class RetryEpisode(Exception):
    """Restart the server and restore the unfinished checkpoint from its original state."""


def execute(src, design, paths, binary):
    retried=set()
    while True:
        try:
            return run_batches(src,design,paths,binary,retried)
        except RetryEpisode as exc:
            retried.add(exc.args)
            mark('RETRY',case=exc.args)


def write_csv(name, rows):
    if rows:
        buf = io.StringIO(newline='')
        writer = csv.DictWriter(buf,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        path = OUT/(name+'.csv')
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(buf.getvalue().encode('utf-8-sig'))
        tmp.replace(path)


def report(design):
    rows, summary, paired = [], [], []
    manifests = pilot.read(OUT/'settings.json')['manifests']
    for p,cid,c in expected(design):
        f = outfile(p,cid,c)
        if not f.exists():
            continue
        d = pilot.read(f)
        s,r = d['score'],d['record']
        rows.append(dict(size=MODEL,precision=p,checkpoint=cid,condition=c,entry=design[cid]['entry'],
                         diagnostic=int(cid in DIAGNOSTIC),imported=int(cid in DIAGNOSTIC and c=='PA'),
                         corrected=s['corrected_end'],ever=s['corrected_ever'],regressions=s['n_regressions'],
                         task=s['task_success'],complete=s['recovery_class']=='ACCEPTED_COMPLETE_REPAIR',
                         seconds=r['wall_seconds'],calls=len(r['executed_calls']),
                         output_limit_hits=sum(u['finish_reason']=='length' for u in d['usage'])))
    for scope in ('all19','other17','diagnostic2'):
        subset=[r for r in rows if scope=='all19' or bool(r['diagnostic'])==(scope=='diagnostic2')]
        for c in CONDITIONS:
            for p in PRECISIONS:
                group=[r for r in subset if (r['condition'],r['precision'])==(c,p)]
                if group:
                    summary.append(dict(scope=scope,condition=c,precision=p,n=len(group),
                        expected={'all19':19,'other17':17,'diagnostic2':2}[scope],
                        corrected=sum(r['corrected'] is True for r in group),
                        unknown=sum(r['corrected'] is None for r in group),
                        task_success=sum(r['task'] for r in group),complete=sum(r['complete'] for r in group),
                        mean_seconds=round(sum(r['seconds'] for r in group)/len(group),2),
                        file_gb=round(manifests[p]['file_bytes']/1e9,3)))
        for p in ('Q8','Q4'):
            base={(r['checkpoint'],r['condition']) for r in subset if r['precision']=='FP16'}
            quant={(r['checkpoint'],r['condition']) for r in subset if r['precision']==p}
            pairs=base & quant
            matched=[r for r in subset if r['precision'] in ('FP16',p) and (r['checkpoint'],r['condition']) in pairs]
            paired.extend(dict(scope=scope,**v) for v in pilot.paired_changes(matched))
    write_csv('episodes',rows)
    write_csv('summary',summary)
    write_csv('paired',paired)
    memory = []
    for p,value in pilot.read(OUT/'settings.json').get('diagnostic_peak_device_mib',{}).items():
        memory.append(dict(precision=p,source='imported_diagnostic',session='prior PA summary',peak_device_mib=value))
    for p in PRECISIONS:
        for f in sorted((OUT/p).glob('server_*/device_vram_mib.csv')):
            readings=[int(line) for line in f.read_text().splitlines() if line.strip().isdigit()]
            if readings:
                memory.append(dict(precision=p,source='new',session=f.parent.name,peak_device_mib=max(readings)))
    write_csv('memory',memory)
    return len(rows)


def archive(name):
    dest = OUT.parent/(name+'.tar.gz')
    tmp = dest.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as tar:
        tar.add(OUT,arcname='main108')
    tmp.replace(dest)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('check','run'))
    args = parser.parse_args()
    previous = Path(os.environ.get('SC_PREVIOUS',Path.home()/'ondevice-secondchance/secondchance_pilot')).resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT.parent/'main108.lock').open('a') as local, (previous/'work/run.lock').open('a') as lock:
        fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            mark('CHECKING')
            src, design, paths, binary = prepare(previous)
            n = report(design)
            print(f'Validated 6 imported PA episodes. Scored {n}/114. Remaining {114-n}.',flush=True)
            if args.command=='check':
                mark('DONE' if n==114 and (OUT.parent/'main108.tar.gz').is_file() else 'CHECKED',
                     completed=n,remaining=114-n)
                return
            failed = execute(src,design,paths,binary)
            n = report(design)
            if failed or n!=114:
                raise RuntimeError(f'Incomplete: {n}/114, remaining {failed}')
            mark('DONE',completed=n,new_total=108)
            archive('main108')
        except Exception as exc:
            completed=sum(f.is_file() for p in PRECISIONS for f in (OUT/p).glob('bfcl-*_*.json'))
            mark('STOPPED',error=str(exc),saved_files=completed)
            (OUT/'last_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            archive('main108_incomplete')
            raise


if __name__=='__main__':
    main()
