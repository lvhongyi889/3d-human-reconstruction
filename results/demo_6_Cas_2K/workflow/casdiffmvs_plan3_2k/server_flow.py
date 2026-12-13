"""Run 2K labeling, dataset archive, training, and evaluation on the Linux worker."""

import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from build_server_monitor import build_monitor

ROOT=Path(__file__).resolve().parent
PYTHON=ROOT.parent/'cas_plan3_pilot/.venv/bin/python'
CORPUS=ROOT/'server_data'
WORKER=os.environ.get('PLAN3_WORKER_NAME','primary')
CHILDREN=[]
QUEUE_LIMIT=8
RESERVED_BYTES=7*2**30


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def write(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def ensure_process(pid_name, log, program):
    pid_file=ROOT/pid_name
    if pid_file.is_file():
        number=pid_file.read_text().split()[0]
        base=Path('/proc')/number
        try:
            args=(base/'cmdline').read_bytes().split(b'\0')
            if str(ROOT)==str((base/'cwd').resolve(strict=True)) and program.encode() in args:
                return
        except (OSError,RuntimeError):
            pass
    environment=os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                       PLAN3_SERVER_ARCHIVE=str(CORPUS),MPLCONFIGDIR='/tmp/cas_plan3_mpl')
    with (ROOT/log).open('ab') as output:
        process=subprocess.Popen([str(PYTHON),program],cwd=ROOT,env=environment,start_new_session=True,
                                 stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    CHILDREN.append(process)
    pid_file.write_text(str(process.pid)+'\n')
    print('STARTED',program,process.pid,flush=True)


def copy_archive(source,target,metadata):
    if not target.is_file():
        temp=target.with_suffix('.part')
        try:
            os.link(source,temp)
        except FileExistsError:
            if not os.path.samefile(temp,source):
                raise
        except OSError as error:
            if error.errno!=errno.EXDEV:
                raise
            shutil.copyfile(source,temp)
        if temp.stat().st_size!=metadata['bytes'] or sha(temp)!=metadata['sha256']:
            temp.unlink()
            raise ValueError(f'Archive failed validation: {source}')
        temp.replace(target)
    else:
        assert target.stat().st_size==metadata['bytes'] and sha(target)==metadata['sha256'],target


def archive_ready(archived):
    routes=read(ROOT/'cluster_routes.json') or {}
    for path in sorted((ROOT/'index').glob('*.json')):
        scan=path.stem
        if scan in archived:
            continue
        record=read(path)
        role=record['role']
        if record['status']=='qualified':
            package=CORPUS/'packs'/role/(scan+'.zip')
            copy_archive(ROOT/'outgoing'/(scan+'.zip'),package,record)
            if role!='train' and WORKER=='primary':
                monitor=ROOT/'monitors'/(scan+'.zip')
                receipt=ROOT/'monitors'/(scan+'.json')
                if not monitor.exists():
                    build_monitor(package,monitor)
                if not receipt.exists():
                    write(receipt,dict(scan=scan,role=role,bytes=monitor.stat().st_size,sha256=sha(monitor),
                                       source_sha256=record['sha256']))
            if routes[scan]==WORKER:
                write(ROOT/'ack'/(scan+'.json'),dict(sha256=record['sha256'],bytes=record['bytes'],destination='server_archive'))
        write(CORPUS/'receipts'/(scan+'.json'),record)
        archived.add(scan)
        print('SERVER_ARCHIVE_COMMITTED',role,scan,record.get('bytes'),flush=True)


def clean_confirmed_mirrors():
    if WORKER=='primary':
        return
    for marker in (ROOT/'cluster_committed').glob('*.json'):
        scan=marker.stem
        archived=read(CORPUS/'receipts'/marker.name)
        ack=read(marker)
        if not archived or archived['status']!='qualified':
            continue
        if ack['sha256']==archived['sha256'] and ack['bytes']==archived['bytes']:
            path=CORPUS/'packs'/archived['role']/(scan+'.zip')
            path.unlink(missing_ok=True)


def main():
    for path in (CORPUS/'receipts',*(CORPUS/'packs'/r for r in ('train','validation','test')),
                 ROOT/'monitors',ROOT/'cluster_committed'):
        path.mkdir(parents=True,exist_ok=True)
    manifest=read(ROOT/'splits/person_split_manifest.json')
    queue=read(ROOT/'server_code/render_queue.json')
    expected={scan for split in manifest['splits'].values() for person in split['persons']
              for scan in person['scans']}
    assert len(queue)==len(expected)==811
    routes=read(ROOT/'cluster_routes.json')
    assert set(routes)==expected
    assignments={row['scan'] for row in queue if routes[row['scan']]==WORKER}
    with (ROOT/'server_flow.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        archived={p.stem for p in (CORPUS/'receipts').glob('*.json')}
        while True:
            CHILDREN[:]=[proc for proc in CHILDREN if proc.poll() is None]
            ensure_process('prep.pid','prep.log','worker.py')
            training=read(ROOT/'results/status.json') or {}
            if WORKER=='primary' and training.get('stage') not in ('complete','needs_identity_repair'):
                ensure_process('train.pid','train.log','train_full.py')
            try:
                archive_ready(archived)
                clean_confirmed_mirrors()
                ready={p.stem for p in (ROOT/'ready').glob('*.json')}
                indexed={p.stem for p in (ROOT/'index').glob('*.json')}
                free=shutil.disk_usage(ROOT).free
                action='waiting_for_2k_rgb'
                if WORKER=='primary' and archived==expected:
                    action='server_dataset_ready'
                    if not (ROOT/'dataset_close.json').is_file():
                        write(ROOT/'dataset_close.json',dict(candidates=len(queue),server_archive_verified=True))
                elif assignments<=archived:
                    action='assigned_scans_complete'
                elif free<RESERVED_BYTES:
                    action='waiting_for_server_disk_space'
                elif len(ready-indexed)>=QUEUE_LIMIT:
                    action='label_worker_queue_full'
                write(ROOT/'server_flow_status.json',dict(stage=action,worker=WORKER,resolution_wh=[1536,2048],
                      candidate_scans=len(queue),assigned_scans=len(assignments),
                      server_labels_verified=len(archived),queued=len(ready-indexed),
                      dataset_archive_bytes=sum(p.stat().st_size for p in (CORPUS/'packs').glob('*/*.zip')),
                      data_disk_available_bytes=free,updated=time.time()))
            except OSError as error:
                traceback.print_exc()
                print('SERVER_STORAGE_RETRY',repr(error),flush=True)
            time.sleep(12)


if __name__=='__main__':
    main()
