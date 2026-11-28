"""Compare three Hero search policies on the same held-out 1K views."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from PIL import Image
import numpy as np
import torch

from train_hero_thuman import Captures, HELD_OUT, load_model, write_json
from hero_depth_range import predict_with_depth_range, silhouette_hull_depth_ranges


POLICIES = ('auto_refine', 'auto_once', 'silhouette_hull')


def silhouettes(folder, capture):
    masks = folder / 'masks'
    masks.mkdir(exist_ok=True)
    for camera in capture['cameras']:
        name = camera['name']
        path = masks / (name + '.png')
        if not path.is_file():
            # The synthetic benchmark generates both files from the same raster hit mask.
            depth = np.load(folder / 'gt_depth' / (name + '.npy'), allow_pickle=False)
            Image.fromarray((depth > 0).astype(np.uint8) * 255).save(path)
    return masks


def aggregate(rows):
    pixels = sum(row['pixels'] for row in rows)
    valid = sum(row['predicted'] for row in rows)
    return dict(views=len(rows), foreground_abs_rel=sum(row['relative_error'] for row in rows) / valid if valid else None,
                depth_coverage=valid / pixels, within_1pct=sum(row['within_1pct'] for row in rows) / pixels,
                severe_views=sum(row['view_abs_rel'] is not None and row['view_abs_rel'] > 1 for row in rows),
                silhouette_range_views=sum(row['range_source'] == 'silhouette_hull' for row in rows),
                median_inference_seconds=float(np.median([row['seconds'] for row in rows])))


@torch.inference_mode()
def evaluate(model, captures, scenes, bounds, probe=False):
    rows = []
    keys = captures.items[:1] if probe else captures.items
    for index, key in enumerate(keys, start=1):
        scan, name = key
        capture = scenes[scan]
        pitch = capture['elevation_degrees'][int(Path(name).stem.split('_')[-1]) // capture['azimuth_views_per_layer']]
        current, source, depth, foreground = captures.batch([key])
        gt = depth[foreground]
        for policy in POLICIES:
            requested = bounds[scan].get(name) if policy == 'silhouette_hull' else None
            # Give all policies the same independent inputs and let Hero cache features within a pass only.
            reference = current.copy()
            start = time.monotonic()
            outputs = predict_with_depth_range(model, reference, source.copy(), int(policy != 'auto_once'), requested)
            prediction = outputs['depth_pred_s0_b1hw'][foreground]
            usable = torch.isfinite(prediction) & (prediction > 0)
            error = ((prediction[usable] - gt[usable]) / gt[usable]).abs()
            near, far = (float(reference[field].item()) for field in ('min_depth', 'max_depth'))
            predicted = int(error.numel())
            relative_error = float(error.sum(dtype=torch.float64).item())
            accurate = int((error <= .01).sum().item())
            support = float(((gt >= near) & (gt <= far)).float().mean().item())
            rows.append(dict(scan=scan, view=name, elevation=pitch, policy=policy,
                             range_source='silhouette_hull' if requested is not None else 'auto', range=[near, far],
                             gt_in_range=support, pixels=int(gt.numel()), predicted=predicted, relative_error=relative_error,
                             view_abs_rel=relative_error / predicted if predicted else None, within_1pct=accurate,
                             seconds=time.monotonic()-start))
        if index % 12 == 0 or index == len(keys):
            print(f'Evaluated {index}/{len(keys)} reference views for each of {len(POLICIES)} policies', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--held-out', required=True, type=Path)
    parser.add_argument('--fine-tuned', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = json.loads(args.config.read_text(encoding='utf-8'))['mvs']['hero']
    torch.set_num_threads(2)
    torch.manual_seed(20261126)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    scans = HELD_OUT[:1] if args.probe else HELD_OUT
    scenes = {scan: json.loads((args.held_out / scan / 'capture.json').read_text(encoding='utf-8')) for scan in scans}
    bounds = {}
    for scan, capture in scenes.items():
        folder = args.held_out / scan
        if not all(view['WH'] == [768, 1024] for view in capture['cameras']):
            raise ValueError(f'Expected native portrait 1K inputs for {scan}')
        bounds[scan] = silhouette_hull_depth_ranges(capture['cameras'], silhouettes(folder, capture))
        print(f'{scan}: silhouette bounds for {len(bounds[scan])}/{len(capture["cameras"])} views', flush=True)

    results = {}
    for name in ('initial', 'fine_tuned'):
        config = settings.copy()
        if name == 'fine_tuned':
            with args.fine_tuned.open('rb') as stream:
                checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
            config.update(checkpoint=str(args.fine_tuned), checkpoint_sha256=checksum)
        print(f'Loading {name} checkpoint', flush=True)
        model, options, state = load_model(config, args.output)
        del state
        captures = Captures(args.held_out, scans, (768, 1024), options.matching_scale)
        rows = evaluate(model, captures, scenes, bounds, args.probe)
        for policy in POLICIES:
            subset = [row for row in rows if row['policy'] == policy]
            angles = sorted({row['elevation'] for row in subset})
            results.setdefault(name, {})[policy] = dict(overall=aggregate(subset),
                by_elevation={angle: aggregate([row for row in subset if row['elevation'] == angle]) for angle in angles})
        write_json(rows, args.output / f'{name}_views.json')
        write_json(results, args.output / 'range_ablation.json')
        del model
        torch.cuda.empty_cache()
    print(json.dumps(results, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
