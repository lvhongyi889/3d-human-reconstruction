"""Run the training workflow in a persistent server process as RGB bundles arrive."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare_pseudo import dump, prepare, sha

ROOT = Path(__file__).resolve().parent
TRAIN_PILOT = ('0002','0011','0019')


def progress(**state):
    dump(ROOT/'workflow_status.json',state)
    print(state,flush=True)


def run_trainer(*arguments):
    return subprocess.run([sys.executable,str(ROOT/'train_pseudo.py'),'--root',str(ROOT),*arguments],check=False).returncode


def main():
    training = json.loads((ROOT/'splits/train.json').read_text())
    validation = json.loads((ROOT/'splits/validation.json').read_text())
    distributed_path = ROOT/'distributed_assignment.json'
    all_scans = training + validation
    distribution = json.loads(distributed_path.read_text()) if distributed_path.is_file() else dict(primary=all_scans,worker=[])
    primary, worker = set(distribution['primary']), set(distribution['worker'])
    assert not primary & worker and primary | worker == set(all_scans)
    assert set(TRAIN_PILOT)<=set(training)
    os.environ['U2NET_HOME'] = str(ROOT/'mask_models')
    os.environ['OMP_NUM_THREADS'] = '6'
    from rembg import new_session
    inbox, output, scratch, errors = (ROOT/name for name in ('rgb_inbox','prepared','scratch','errors'))
    for folder in (inbox,output,scratch,errors):
        folder.mkdir(exist_ok=True)
    mask = ROOT/'mask_models/u2net_human_seg.onnx'
    while not mask.is_file():
        progress(stage='waiting_for_segmentation_weights')
        time.sleep(15)
    mask_sha = sha(mask)
    session = new_session('u2net_human_seg',providers=['CPUExecutionProvider'])

    def fill(scans, stage):
        while True:
            pending = [scan for scan in scans if not (output/scan/'frozen.json').is_file()]
            previously_failed = [scan for scan in pending if (errors/(scan+'.json')).exists()]
            if not pending or len(pending) == len(previously_failed):
                return previously_failed
            ready = [scan for scan in pending if scan not in previously_failed and (inbox/(scan+'.zip')).is_file()]
            progress(stage=stage,prepared=len(scans)-len(pending),total=len(scans),
                     queued=len(ready),failed=previously_failed)
            for scan in ready:
                if shutil.disk_usage(ROOT).free < 5*1024**3:
                    raise RuntimeError('Less than 5 GiB free on server work volume')
                started=time.monotonic()
                try:
                    frozen = prepare(inbox/(scan+'.zip'),output,scratch,session,mask_sha,6)
                    coverage = list(frozen['foreground_coverage'].values())
                    print(f'{scan} frozen; foreground coverage {sum(coverage)/len(coverage):.2%}; '
                          f'{time.monotonic()-started:.1f} seconds',flush=True)
                except Exception as exc:
                    import traceback
                    dump(errors/(scan+'.json'),dict(scan=scan,error=str(exc),traceback=traceback.format_exc()))
                    traceback.print_exc()
            if not ready:
                time.sleep(20)

    probe = ROOT/'runs/probe.json'
    if not probe.is_file():
        ready_pilots = [scan for scan in TRAIN_PILOT if (output/scan/'frozen.json').is_file()]
        if not ready_pilots:
            fill([scan for scan in TRAIN_PILOT if scan in primary],'prepare_pilot')
            ready_pilots = [scan for scan in TRAIN_PILOT if (output/scan/'frozen.json').is_file()]
        if not ready_pilots:
            raise RuntimeError('No valid training pilot scan available for the backward probe')
        progress(stage='backward_probe',pilot_scans=ready_pilots)
        result = run_trainer('--batch','2','--probe',*ready_pilots)
        if result and run_trainer('--batch','1','--probe',*ready_pilots):
            raise RuntimeError('Backward probe failed at both batch sizes; see logs')
    batch = json.loads(probe.read_text())['batch']
    fill([scan for scan in all_scans if scan in primary],'prepare_primary_shard')
    while True:
        missing = [scan for scan in all_scans if not (output/scan/'frozen.json').is_file()]
        if not missing:
            break
        failures = [scan for scan in missing if (errors/(scan+'.json')).is_file()]
        progress(stage='waiting_for_remaining_labels',prepared=len(all_scans)-len(missing),
                 total=len(all_scans),missing_worker=sum(scan in worker for scan in missing),failed=failures)
        time.sleep(45)
    complete = ROOT/'runs/training_complete.json'
    if not complete.is_file():
        progress(stage='training',training_scans=len(training),validation_scans=len(validation))
        if run_trainer('--batch',str(batch)):
            raise RuntimeError('Training process failed; see logs')
    progress(stage='training_complete',report=json.loads(complete.read_text()))


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        progress(stage='failed',error=str(error))
        raise
