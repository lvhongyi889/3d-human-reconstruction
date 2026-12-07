"""Prepare the worker shard offline and bundle each frozen scan for the operator relay."""
import json
import os
from pathlib import Path
import time
import traceback
from zipfile import ZipFile, ZIP_STORED

from prepare_pseudo import dump, prepare, sha

ROOT = Path(__file__).resolve().parent


def bundle(scan):
    dest = ROOT/'prepared'/scan
    out = ROOT/'outgoing'/f'{scan}.zip'
    if out.is_file():
        return
    temporary = out.with_suffix('.tmp')
    with ZipFile(temporary, 'w', ZIP_STORED) as zipped:
        for path in sorted(dest.rglob('*')):
            if path.is_file():
                zipped.write(path, path.relative_to(dest).as_posix())
    temporary.replace(out)


def main():
    os.environ['U2NET_HOME'] = str(ROOT/'mask_models')
    os.environ['OMP_NUM_THREADS'] = '6'
    from rembg import new_session
    assignment = json.loads((ROOT/'distributed_assignment.json').read_text())
    work = assignment['worker']
    assert len(work) == len(set(work)) and not set(work) & set(assignment['primary'])
    for name in ('rgb_inbox', 'prepared', 'scratch', 'errors', 'outgoing'):
        (ROOT/name).mkdir(exist_ok=True)
    mask = ROOT/'mask_models/u2net_human_seg.onnx'
    mask_sha = sha(mask)
    session = new_session('u2net_human_seg', providers=['CPUExecutionProvider'])
    while True:
        frozen = {path.name for path in (ROOT/'prepared').iterdir() if (path/'frozen.json').is_file()}
        pending = [scan for scan in work if scan not in frozen]
        if not pending:
            break
        ready = [scan for scan in pending
                 if (ROOT/'rgb_inbox'/f'{scan}.zip').is_file()
                 and not (ROOT/'errors'/f'{scan}.json').is_file()]
        dump(ROOT/'worker_status.json', dict(stage='prepare_offline',
             prepared=len(work)-len(pending), total=len(work),
             waiting_for_rgb=len(pending)-len(ready)))
        if not ready:
            waiting = [scan for scan in pending if not (ROOT/'rgb_inbox'/f'{scan}.zip').is_file()]
            if not waiting:
                print('remaining scans all failed; stopping', flush=True)
                break
            time.sleep(30)
            continue
        for scan in ready:
            started = time.monotonic()
            try:
                prepare(ROOT/'rgb_inbox'/f'{scan}.zip', ROOT/'prepared', ROOT/'scratch',
                        session, mask_sha, 6)
                bundle(scan)
                print(f'{scan} prepared in {time.monotonic()-started:.1f}s', flush=True)
            except Exception as error:
                dump(ROOT/'errors'/f'{scan}.json',
                     dict(scan=scan, error=str(error), traceback=traceback.format_exc()))
                print(f'{scan} failed: {error}', flush=True)
    dump(ROOT/'worker_status.json', dict(stage='prepare_offline_complete', total=len(work)))
    print('worker shard complete', flush=True)


if __name__ == '__main__':
    main()
