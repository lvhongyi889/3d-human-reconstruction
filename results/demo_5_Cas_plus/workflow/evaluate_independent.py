"""Run the frozen 89-scan CasDiffMVS test with a paired official baseline."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

import original_trainer as base
from prepare_pseudo import NAMES, prepare
from train_pseudo import PreparedCaptures


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def freeze(destination, source, digest):
    if not destination.is_file():
        temporary = destination.with_suffix('.tmp')
        shutil.copyfile(source, temporary)
        if base.sha(temporary) != digest:
            raise ValueError(f'Checkpoint changed during snapshot: {source}')
        temporary.replace(destination)
    if base.sha(destination) != digest:
        raise ValueError(f'Checkpoint snapshot checksum mismatch: {destination}')


def init_protocol(root, work):
    plan = read(root / 'training_plan.json')
    groups = {}
    for role in ('train', 'validation', 'test'):
        path = root / 'splits' / f'{role}.json'
        if base.sha(path) != plan['splits'][role]['scan_list_sha256']:
            raise ValueError(f'Active split differs from the training plan: {role}')
        groups[role] = read(path)
    scans = groups['test']
    if len(scans) != 89 or len(set(scans)) != 89 or set(scans) & (set(groups['train']) | set(groups['validation'])):
        raise ValueError('Expected the fixed and disjoint 89-scan test list')
    completion = read(root / 'runs/training_complete.json')
    if completion['selected'] != 'best.ckpt' or completion['test_views_used'] != 0:
        raise ValueError('Expected the validation-selected checkpoint with no test views used in training')
    manifest = read(root / 'runs/dataset_manifest.json')
    if set(scans) & (manifest['train'].keys() | manifest['validation'].keys()):
        raise ValueError('Test scan present in the training manifest')
    source_roles = {}
    for row in read(root / 'person_assignments.json'):
        for scan in row['scans']:
            source_roles[scan] = row['person']
    people = {scan: source_roles[scan] for scan in scans}
    if set(people.values()) != set(plan['evaluation']['test_persons']):
        raise ValueError('Test person assignment differs from the training plan')
    if set(people.values()) & {source_roles[s] for s in groups['train'] + groups['validation']}:
        raise ValueError('A test person is also present in training or validation')
    models = {'official': root / 'official.ckpt', 'fine_tuned': root / 'runs/best.ckpt'}
    protocol = dict(test_scans=scans, people=people, resolution_wh=list(base.SIZE), planned_views=36 * len(scans),
        plan_sha256=base.sha(root / 'training_plan.json'), test_split_sha256=base.sha(root / 'splits/test.json'),
        checkpoint_sha256={name: base.sha(path) for name, path in models.items()},
        rgb_sha256={s: base.sha(root / 'rgb_inbox' / f'{s}.zip') for s in scans},
        pipeline_sha256={p.name: base.sha(p) for p in (Path(__file__), root / 'prepare_pseudo.py',
            root / 'rescue_20261205_final/rescue_labels.py', root / 'train_pseudo.py', root / 'original_trainer.py')},
        mask_sha256=base.sha(root / 'mask_models/u2net_human_seg.onnx'),
        view_seed='123 + int(scan) * 100 + int(view_index)', paired_inputs=True,
        primary_metric='mean per view, then per scan, then equally over people',
        metric_scope='agreement with frozen COLMAP camera-Z pseudo-depth',
        selection_scope='validation only', used_for_training=False)
    path = work / 'protocol.json'
    if path.is_file():
        if read(path) != protocol:
            raise ValueError('Test protocol or an input changed after the evaluation was started')
    else:
        base.json_save(path, protocol)
    for name, source in models.items():
        freeze(work / f'{name}.ckpt', source, protocol['checkpoint_sha256'][name])
    return protocol


def repair_category(error):
    if error.startswith('SfM quality gate'):
        registered = max(map(int, re.findall(r"\('[^']+',\s*(\d+),", error)), default=0)
        if registered == 36:
            return 'reprojection'
        return 'registration' if registered >= 30 else 'fragmented_sfm'
    if error.startswith('Fewer than four covisible'):
        return 'covisibility'
    if error.startswith('Insufficient projected SfM landmarks'):
        return 'bounds'
    if error.startswith('All 36 views lack usable depth'):
        return 'depth'
    return None


def prepare_test(root, work, protocol, threads):
    os.environ['U2NET_HOME'] = str(root / 'mask_models')
    os.environ['OMP_NUM_THREADS'] = str(threads)
    from rembg import new_session
    sys.path.insert(0, str(root / 'rescue_20261205_final'))
    import rescue_labels

    session = new_session('u2net_human_seg', providers=['CPUExecutionProvider'])
    output, scratch, audit = (work / name for name in ('prepared', 'scratch', 'preparation_audit'))
    for path in (output, scratch, audit):
        path.mkdir(exist_ok=True)
    inbox = work / 'rgb_inbox'
    if not inbox.is_symlink():
        inbox.symlink_to(root / 'rgb_inbox', target_is_directory=True)
    if inbox.resolve() != (root / 'rgb_inbox').resolve():
        raise ValueError('Test repair inbox points to a different input directory')
    scans = protocol['test_scans']
    mask_sha = protocol['mask_sha256']
    for index, scan in enumerate(scans, 1):
        frozen, result = output / scan / 'frozen.json', audit / f'{scan}.json'
        if frozen.is_file() or (result.is_file() and read(result)['status'] == 'label_failed'):
            continue
        if shutil.disk_usage(work).free < 2 * 1024**3:
            raise RuntimeError('Test volume has less than 2 GiB free before PatchMatch')
        status(work, 'preparing_test_labels', scan=scan, queue_index=index, total_scans=len(scans),
            labels_ready=sum((output / s / 'frozen.json').is_file() for s in scans))
        archive = root / 'rgb_inbox' / f'{scan}.zip'
        start = time.monotonic()
        record = {'scan': scan, 'person': protocol['people'][scan]}
        try:
            prepare(archive, output, scratch, session, mask_sha, threads)
        except (OSError, ValueError, RuntimeError) as exc:
            record['standard_error'] = str(exc)
            kind = repair_category(str(exc))
            if kind is None:
                raise
            record['repair_category'] = kind
            try:
                with tempfile.TemporaryDirectory(prefix=f'repair-{scan}-', dir=scratch) as folder:
                    stage = Path(folder)
                    try:
                        rescue_labels.sparse(work, stage, scan, kind, session, threads)
                        rescue_labels.dense(work, stage, scan, mask_sha)
                    finally:
                        attempts = stage / scan / 'sparse_attempts.json'
                        if attempts.is_file():
                            record['sparse_attempts'] = read(attempts)
            except (ValueError, RuntimeError) as retry:
                record['repair_error'] = str(retry)
        record.update(status='ready' if frozen.is_file() else 'label_failed', seconds=round(time.monotonic() - start, 1))
        base.json_save(result, record)
        print('test label', scan, record['status'], record['seconds'], flush=True)
    return [s for s in scans if (output / s / 'frozen.json').is_file()]


def inputs(data, scan, name):
    _, sources = data.views[scan, name]
    group = [name, *sources]
    photos = np.stack([data.rgb(scan, view).transpose(2, 0, 1) for view in group])
    images = torch.from_numpy(photos[None]).cuda().float().div_(255)
    matrices = torch.from_numpy(np.stack([data.views[scan, view][0] for view in group])[None]).cuda()
    projections = {}
    for stage, stride in enumerate((8, 4, 2, 1), 1):
        projection = matrices.clone()
        projection[:, :, 1, :2] /= stride
        projections[f'stage{stage}'] = projection
    near, far = data.bounds[scan]
    disparities = torch.from_numpy(np.linspace(1 / far, 1 / near, 384, dtype=np.float32)[None]).cuda()
    return list(images.unbind(1)), projections, disparities


def macro(rows):
    return {key: float(np.mean([row[key] for row in rows if key in row]))
            for key in sorted(set().union(*rows))}


@torch.inference_mode()
def compare_scan(models, data, scan):
    views, per_model = {}, defaultdict(list)
    for name in NAMES:
        sample = inputs(data, scan, name)
        with Image.open(data.root / scan / 'masks' / (name + '.png')) as image:
            foreground = torch.from_numpy((np.asarray(image) > 0)[None]).cuda()
        edge = base.boundary(foreground).reshape(-1)
        foreground = foreground.reshape(-1)
        lt = data.root / scan / 'labels' / f'{name}.npz'
        idx = torch.empty(0, dtype=torch.long, device='cuda')
        if lt.is_file():
            with np.load(lt, allow_pickle=False) as label:
                idx = torch.from_numpy(label['indices'].astype(np.int64)).cuda()
                target = torch.from_numpy(label['depth']).cuda()
        has_target = idx.numel() > 0
        edge_in_target = edge[idx]
        scores = {}
        for variant, model in models.items():
            torch.manual_seed(123 + int(scan) * 100 + int(name[5:8]))
            depth = model(*sample)['depth'][-1].reshape(-1)
            valid = torch.isfinite(depth) & (depth > 0)
            row = dict(supervision_coverage=float(idx.numel() / int(foreground.sum())),
                contour_supervision_coverage=float(edge_in_target.sum() / edge.sum().clamp_min(1)),
                model_valid_coverage=float((valid & foreground).sum() / foreground.sum()),
                contour_model_valid_coverage=float((valid & edge).sum() / edge.sum().clamp_min(1)))
            if has_target:
                if not valid[idx].all():
                    raise ValueError(f'Invalid model depth on a fixed teacher pixel: {variant}/{scan}/{name}')
                error = (depth[idx] - target).abs() / target.clamp_min(1e-8)
                row['absrel'] = float(error.mean())
                if edge_in_target.any():
                    row['contour_absrel'] = float(error[edge_in_target].mean())
                if (~edge_in_target).any():
                    row['interior_absrel'] = float(error[~edge_in_target].mean())
            scores[variant] = row
            per_model[variant].append(row)
        views[name] = dict(valid_teacher_pixels=idx.numel(), metrics=scores)
    return dict(scan=scan, evaluated_views=len(views), labeled_views=sum(v['valid_teacher_pixels'] > 0 for v in views.values()),
        views=views, metrics={name: macro(rows) for name, rows in per_model.items()})


def compare_models(root, work, protocol, scans):
    data = PreparedCaptures(work / 'prepared', scans)
    manifest = dict(test_label_sha256=data.hashes, rejected_references=data.rejected)
    manifest_path = work / 'frozen_test_labels.json'
    if manifest_path.is_file() and read(manifest_path) != manifest:
        raise ValueError('The test labels changed after evaluation started')
    base.json_save(manifest_path, manifest)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    base.seed_all()
    args = SimpleNamespace(upstream=root / 'upstream', checkpoint=work / 'official.ckpt')
    models = {name: base.load_model(args) for name in ('official', 'fine_tuned')}
    fine_tuned = torch.load(work / 'fine_tuned.ckpt', map_location='cpu', weights_only=True)
    models['fine_tuned'].load_state_dict(fine_tuned['model'], strict=True)
    for model in models.values():
        model.eval()
        model.test = True
    rows = {}
    for scan in scans:
        path = work / 'per_scan' / f'{scan}.json'
        if not path.is_file():
            status(work, 'paired_model_inference', scan=scan, completed_scans=len(rows), total_inference_scans=len(scans))
            base.json_save(path, compare_scan(models, data, scan))
        rows[scan] = read(path)
        print('paired inference', scan, len(rows), '/', len(scans), flush=True)
    variants = {}
    for name in models:
        by_person = defaultdict(list)
        by_scan = {scan: row['metrics'][name] for scan, row in rows.items()}
        for scan, row in by_scan.items():
            by_person[protocol['people'][scan]].append(row)
        groups = {person: macro(metrics) for person, metrics in by_person.items()}
        variants[name] = dict(overall=macro(list(groups.values())), by_person=groups, by_scan=by_scan)
    failures = sorted(set(protocol['test_scans']) - set(scans))
    return dict(status='complete_with_label_failures' if failures else 'complete', selected_update=fine_tuned['update'],
        planned_test_scans=len(protocol['test_scans']), evaluated_scans=len(scans),
        planned_views=protocol['planned_views'], evaluated_views=sum(r['evaluated_views'] for r in rows.values()),
        labeled_views=sum(r['labeled_views'] for r in rows.values()), unscored_scans=failures,
        metric_scope=protocol['metric_scope'], models=variants, protocol_sha256=base.sha(work / 'protocol.json'))


def status(work, stage, **fields):
    row = dict(stage=stage, **fields)
    base.json_save(work / 'status.json', row)
    print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    root, work = args.root.resolve(), args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    try:
        protocol = init_protocol(root, work)
        scans = prepare_test(root, work, protocol, args.threads)
        if not scans:
            raise ValueError('No scans passed test label preparation')
        result = compare_models(root, work, protocol, scans)
        for name, source in (('official', root / 'official.ckpt'), ('fine_tuned', root / 'runs/best.ckpt')):
            if base.sha(source) != protocol['checkpoint_sha256'][name] or base.sha(work / f'{name}.ckpt') != protocol['checkpoint_sha256'][name]:
                raise ValueError(f'Checkpoint changed during test: {name}')
        base.json_save(work / 'report.json', result)
        status(work, result['status'], evaluated_scans=result['evaluated_scans'], evaluated_views=result['evaluated_views'],
               labeled_views=result['labeled_views'], unscored_scans=result['unscored_scans'])
    except Exception as exc:
        status(work, 'failed', error=str(exc))
        traceback.print_exc()
        raise SystemExit(1) from exc


if __name__ == '__main__':
    main()
