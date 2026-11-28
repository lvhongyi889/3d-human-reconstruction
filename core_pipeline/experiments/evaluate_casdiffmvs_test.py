"""Evaluate the frozen CasDiffMVS weights on the approved 56-scan test set."""
import argparse
from collections import defaultdict
import datetime
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import torch

import train_casdiffmvs_thuman as training


FINAL_SHA = 'b0f25ecfe1334d7876c280af9086ee2b9b08ae739f88e83e7a9e58f0fe2a0c12'
TRAINER_SHA = 'aa1fd93611627708964ecf888634674aef88b64db3434c782e71bb4cf04b2dba'


class TestCaptures(training.Captures):
    def batch(self, keys, device='cuda'):
        sample = super().batch(keys, device)
        self.active_keys = keys
        self.active_sample = sample
        return sample


def evaluate_one(model, data, name, output):
    folder = output / name
    folder.mkdir(exist_ok=True)
    rows = []
    index = 0
    start = time.monotonic()

    def record(module, inputs, outputs):
        nonlocal index
        if module.training or torch.is_grad_enabled():
            raise RuntimeError('Test evaluation must be inference-only')
        if data.active_keys != [data.items[index]]:
            raise ValueError('Unexpected reference order')
        scan, view = data.active_keys[0]
        prediction = outputs['depth'][-1][0].detach().float().cpu().numpy()
        truth = data.active_sample['depth']['stage4'][0].cpu().numpy()
        valid = data.active_sample['mask']['stage4'][0].cpu().numpy()
        if not np.all(np.isfinite(prediction[valid]) & (prediction[valid] > 0)):
            raise FloatingPointError(f'Invalid prediction: {scan}/{view}')
        band = (cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 5) & valid
        error = np.abs(prediction - truth)
        relative = error / np.maximum(truth, 1e-8)
        inner = valid & ~band
        row = dict(scan=scan, reference=view,
            elevation=[-25, 0, 25][int(Path(view).stem.split('_')[-1]) // 12],
            foreground_pixels=int(valid.sum()), valid_fraction=1.,
            absrel=float(relative[valid].mean(dtype=np.float64)),
            contour_absrel=float(relative[band].mean(dtype=np.float64)),
            interior_absrel=float(relative[inner].mean(dtype=np.float64)),
            mae_body_heights=float(error[valid].mean(dtype=np.float64)),
            rmse_body_heights=float(np.sqrt(np.square(error[valid].astype(np.float64)).mean())),
            contour_p95=float(np.quantile(relative[band], .95)),
            within_1pct=float((relative[valid] <= .01).mean()))
        rows.append(row)
        target = folder / 'predictions' / scan / (view + '.npy')
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix('.npy.tmp')
        with pending.open('wb') as stream:
            np.save(stream, prediction, allow_pickle=False)
        pending.replace(target)
        index += 1
        if index % 36 == 0:
            training.json_save(output / 'status.json', dict(status='running', model=name,
                completed_views=index, total_views=len(data.items), completed_scans=index // 36,
                seconds=time.monotonic()-start))

    handle = model.register_forward_hook(record)
    try:
        metrics = training.evaluate(model, data, data.items, name+'_test')
    finally:
        handle.remove()
    if index != 2016 or len(rows) != 2016:
        raise ValueError('Incomplete test inference')
    extra = ('mae_body_heights', 'rmse_body_heights', 'contour_p95')
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['scan']].append(row)
    metrics['extra_by_scan'] = {scan: {key:float(np.mean([r[key] for r in group])) for key in extra}
                                for scan,group in grouped.items()}
    metrics['extra_overall'] = {key:float(np.mean([r[key] for r in metrics['extra_by_scan'].values()])) for key in extra}
    metrics['by_elevation'] = {str(elevation): {
        key:float(np.mean([row[key] for row in rows if row['elevation']==elevation]))
        for key in ('absrel','contour_absrel','interior_absrel','within_1pct')}
        for elevation in (-25,0,25)}
    metrics['per_view'] = rows
    training.json_save(folder/'metrics.json', metrics)
    print(name+' complete: '+json.dumps(metrics['overall']), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root=args.root.resolve()
    output=root/'test_56/results'
    output.mkdir(parents=True,exist_ok=True)
    if training.sha(Path(training.__file__)) != TRAINER_SHA:
        raise ValueError('The validated evaluation implementation has changed')
    groups=training.splits(root/'splits')
    final=root/'runs/casdiffmvs_thuman_1k_best.ckpt'
    official=root/'assets/casdiffmvs_blendmvg.ckpt'
    if training.sha(final)!=FINAL_SHA or training.sha(official)!=training.INITIAL_SHA:
        raise ValueError('Frozen checkpoint checksum mismatch')
    frozen=json.loads((root/'test_56/frozen_manifest.json').read_text())
    if frozen['fine_tuned_sha256']!=FINAL_SHA or frozen['test_split_sha256']!=training.SPLIT_SHA['test']:
        raise ValueError('Unexpected frozen test protocol')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    training.seed_all()
    data=TestCaptures(root/'test_56/captures',groups['test'],root/'capture_receipt.json')
    if len(data.items)!=2016:
        raise ValueError('Expected 56 scans and 2016 test references')
    manifest=dict(frozen=frozen, evaluator_sha256=training.sha(__file__), trainer_sha256=TRAINER_SHA,
        checkpoint_hashes=dict(official=training.INITIAL_SHA,fine_tuned=FINAL_SHA),
        test_capture_hashes=data.hashes, options=vars(training.model_options()),
        width_height=[768,1024],views_per_scan=36,sources_per_reference=4,
        seed_policy='123 + scan_id*100 + view_index; identical noise per reference for both weights',
        metric_policy='Same foreground/5-pixel contour masks and scan-macro AbsRel as validation',
        predictions='Unmasked native camera-Z float32 arrays in body-height units',
        test_used_for_training=False,checkpoint_selection_on_test=False,pointr_outputs_used=False,
        source_scope='0000-0552 only; part3 excluded',started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    existing=output/'manifest.json'
    if existing.exists():
        old=json.loads(existing.read_text())
        for key in manifest.keys()-{'started_at'}:
            if old[key]!=json.loads(json.dumps(manifest[key])):
                raise ValueError(f'Refusing to change a frozen test run: {key}')
        manifest=old
    else:
        if shutil.disk_usage(root).free < 15*2**30:
            raise RuntimeError('Insufficient free space for both sets of raw predictions')
        training.json_save(existing,manifest)
    options=argparse.Namespace(checkpoint=official,upstream=root/'upstream')
    model=training.load_model(options)
    model.requires_grad_(False)
    results={}
    for name,path in [('official',official),('fine_tuned',final)]:
        state=torch.load(path,map_location='cpu',weights_only=True)['model']
        model.load_state_dict(state,strict=True)
        del state
        cached=output/name/'metrics.json'
        if cached.exists():
            results[name]=json.loads(cached.read_text())
        else:
            results[name]=evaluate_one(model,data,name,output)
    baseline,candidate=results['official'],results['fine_tuned']
    change={key:100*(1-candidate['overall'][key]/baseline['overall'][key])
            for key in ('absrel','contour_absrel','interior_absrel')}
    improved={key:sum(candidate['by_scan'][scan][key]<baseline['by_scan'][scan][key]
                     for scan in groups['test']) for key in change}
    paired=[dict(scan=scan,official=baseline['by_scan'][scan],fine_tuned=candidate['by_scan'][scan],
                 absrel_relative_reduction_pct=100*(1-candidate['by_scan'][scan]['absrel']/baseline['by_scan'][scan]['absrel']))
            for scan in groups['test']]
    result=dict(status='completed',test_scans=56,reference_views=2016,width_height=[768,1024],
        official=baseline,fine_tuned=candidate,relative_error_reduction_pct=change,
        improved_scans=improved,paired_by_scan=paired,checkpoint_sha256=FINAL_SHA,
        protocol=manifest,test_used_for_training=False,weights_modified=False,
        completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if training.sha(final)!=FINAL_SHA:
        raise RuntimeError('Frozen checkpoint was modified during evaluation')
    training.json_save(output/'result.json',result)
    training.json_save(output/'status.json',dict(status='completed',test_scans=56,
        reference_views_per_model=2016,relative_error_reduction_pct=change))
    print('TEST COMPLETE '+json.dumps(dict(relative_error_reduction_pct=change,improved_scans=improved)),flush=True)


if __name__=='__main__':
    main()
