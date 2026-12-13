"""Prepare the complete set of 2K labels and frozen five-view crop plans."""

from collections import Counter
import errno
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from zipfile import ZipFile, ZIP_STORED

import numpy as np

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / 'cas_plan3_pilot'
sys.path.insert(0, str(PILOT))
import patch_geometry as patches
from prepare_native import NAMES, dump, prepare, sha

NAMES_SET = set(NAMES)


def read(path):
    return json.loads(path.read_bytes())


def role_index():
    manifest = read(ROOT/'splits/person_split_manifest.json')
    people, lookup = set(), {}
    for role, split in manifest['splits'].items():
        path = ROOT/'splits'/split['scans_file']
        assert sha(path) == split['sha256']
        candidate = set(read(path))
        for person in split['persons']:
            assert person['person'] not in people
            people.add(person['person'])
            for scan in person['scans']:
                assert scan in candidate and scan not in lookup
                lookup[scan] = dict(scan=scan, role=role, person=person['person'])
                candidate.remove(scan)
        assert not candidate
    assert len(people)==103 and len(lookup)==811
    return lookup


def patch_pack(folder):
    plan_dir = folder/'patch_depth'
    if (folder/'patches.json').is_file():
        return read(folder/'patches.json')
    plan_dir.mkdir(exist_ok=True)
    rows = patches.collect([folder])
    plan = []
    for row in rows:
        name = f"{row['view']}.{row['tag']}.npz"
        z = row['depth']
        lo, hi = row['bounds']
        q = np.zeros(z.size, np.uint16)
        ids = np.flatnonzero(z)
        q[ids] = (np.clip(np.round((z.flat[ids] - lo) / (hi - lo) * 65534), 0, 65534)
                  .astype(np.uint16) + 1)
        np.savez_compressed(plan_dir / name, q=q.reshape(z.shape))
        plan.append(dict(tag=row['tag'], view=row['view'], group=row['group'], bounds=row['bounds'],
                         proj=row['proj'].tolist(), depth_file=f'patch_depth/{name}',
                         valid_pixels=row['valid_pixels'], roi_valid_pixels=row['roi_valid_pixels'],
                         valid_fraction=row['valid_fraction']))
    dump(folder/'patches.json', plan)
    return plan


def publish(folder, entry, metadata):
    scan = entry['scan']
    plans = patch_pack(folder)
    if not plans:
        raise ValueError('No reproducible five-view patches passed the geometry and supervision gates')
    final = ROOT/'outgoing'/f'{scan}.zip'
    pending = final.with_suffix('.part')
    with ZipFile(pending, 'w', ZIP_STORED, allowZip64=True) as package:
        for p in sorted(folder.rglob('*')):
            relative = p.relative_to(folder)
            # Training and validation consume images, patch_depth and patches.json;
            # the full-resolution labels and masks are not archived (half the transfer size).
            if p.is_file() and relative.parts[0] not in ('labels', 'masks'):
                package.write(p, relative.as_posix())
    with pending.open('rb') as file:
        os.fsync(file.fileno())
    digest = sha(pending)
    pending.replace(final)
    coverage = list(metadata['foreground_coverage'].values())
    sizes = Counter(row['tag'] for row in plans)
    result = dict(entry, status='qualified', bytes=final.stat().st_size, sha256=digest,
                  resolution_wh=[1536,2048], sfm_views=metadata['registered_views'], sfm_reproj_px=metadata['sfm_median_reprojection_pixels'],
                  label_views=len(metadata['eligible_references']), attempted_label_views=len(metadata['teacher_subset']),
                  coverage_median=float(np.median(coverage)), patches=dict(sizes))
    dump(ROOT/'index'/f'{scan}.json', result)
    print('LABEL_READY', json.dumps(result), flush=True)


def unpack(scan, ticket):
    final = ROOT/'inbox'/f'{scan}.zip'
    raw = ROOT/'rgb_work'/scan
    if raw.is_dir():
        if all((raw/name).is_file() and sha(raw/name)==digest for name,digest in ticket['rgb_sha256'].items()):
            return raw
        shutil.rmtree(raw)
    if final.stat().st_size != ticket['bytes'] or sha(final)!=ticket['sha256']:
        raise ValueError('Uploaded archive failed hash verification')
    with ZipFile(final) as bundle:
        assert len(bundle.namelist())==36 and set(bundle.namelist())==NAMES_SET
        raw.mkdir()
        for name in NAMES:
            with bundle.open(name) as src, (raw/name).open('wb') as dest:
                shutil.copyfileobj(src,dest)
    return raw


def collect_acks(indices):
    for path in (ROOT/'ack').glob('*.json'):
        scan = path.stem
        if scan not in indices:
            continue
        receipt = ROOT/'index'/path.name
        package = ROOT/'outgoing'/f'{scan}.zip'
        if not receipt.is_file() or not package.is_file():
            continue
        entry, ack = read(receipt), read(path)
        if entry.get('sha256')==ack.get('sha256') and ack.get('bytes')==package.stat().st_size:
            package.unlink()


def heartbeat(stage, scan=None):
    dump(ROOT/'prep_status.json', dict(stage=stage,scan=scan,updated=time.time()))


def handle(ticket_path, official, session, mask_sha):
    scan = ticket_path.stem
    ticket = read(ticket_path)
    entry = official[scan]
    if ticket.get('render_error'):
        dump(ROOT/'index'/ticket_path.name,dict(entry,status='render_failed',reason=ticket['render_error']))
        print('RENDER_EXCLUDED',scan,ticket['render_error'],flush=True)
        return
    assert entry['role']==ticket['role'] and set(ticket['rgb_sha256'])==NAMES_SET and ticket.get('resolution_wh')==[1536,2048]
    folder = ROOT/'labels_work'/scan
    heartbeat('sfm_patchmatch',scan)
    raw = unpack(scan,ticket)
    metadata = prepare(raw,ROOT/'labels_work',ROOT/'scratch',session,mask_sha,8,ticket['rgb_sha256'])
    heartbeat('crop_pack',scan)
    publish(folder,entry,metadata)


def main():
    os.environ['U2NET_HOME'] = str(PILOT/'mask_models')
    os.environ['OMP_NUM_THREADS'] = '6'
    from rembg import new_session
    for name in ('ready','index','inbox','outgoing','ack','scratch','rgb_work','labels_work'):
        (ROOT/name).mkdir(exist_ok=True)
    mask_sha = sha(PILOT/'mask_models/u2net_human_seg.onnx')
    assert mask_sha=='01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c'
    official = role_index()
    session = new_session('u2net_human_seg',providers=['CPUExecutionProvider'])
    heartbeat('waiting_for_rgb')
    while True:
        collect_acks(official)
        tickets = [p for p in (ROOT/'ready').glob('*.json') if p.stem in official
                   and not (ROOT/'index'/p.name).is_file()]
        if not tickets or shutil.disk_usage(ROOT).free < 7*2**30:
            heartbeat('waiting_for_rgb' if not tickets else 'waiting_for_archive_offload')
            if all((ROOT/'index'/f'{scan}.json').is_file() for scan in official):
                heartbeat('all_candidates_processed')
            time.sleep(10)
            continue
        path = min(tickets,key=lambda p: read(p)['ordinal'])
        scan = path.stem
        try:
            handle(path,official,session,mask_sha)
        except (AssertionError, ValueError, FileNotFoundError, RuntimeError) as error:
            traceback.print_exc()
            if 'out of memory' in str(error).lower():
                heartbeat('resource_blocked',scan)
                time.sleep(90)
                continue
            dump(ROOT/'index'/path.name,dict(official[scan],status='label_failed',reason=repr(error)))
            print('LABEL_EXCLUDED',scan,repr(error),flush=True)
        except OSError as error:
            if error.errno not in (errno.ENOSPC,errno.EIO):
                raise
            heartbeat('storage_retry',scan)
            time.sleep(60)
            continue
        for name in ('rgb_work','labels_work'):
            work=ROOT/name/scan
            if work.is_dir():
                shutil.rmtree(work)
        (ROOT/'inbox'/f'{scan}.zip').unlink(missing_ok=True)


if __name__=='__main__':
    main()
