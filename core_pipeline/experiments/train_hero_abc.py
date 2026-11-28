"""Run paired 1K Hero decoder experiments on a fixed 36-view orbit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from train_hero_thuman import Captures, HELD_OUT, atomic_save, depth_loss, load_model, write_json
from hero_depth_range import predict_with_depth_range, silhouette_hull_depth_ranges


SIZE = (768, 1024)
PITCHES = [-25, 0, 25]
SEED = 20261126
BATCH, ACCUMULATION = 2, 4


def capture_manifest(root, scans):
    records = {}
    for scan in scans:
        path = root / scan / 'capture.json'
        source = path.read_bytes()
        capture = json.loads(source)
        cameras = capture['cameras']
        if (capture['elevation_degrees'] != PITCHES or capture['azimuth_views_per_layer'] != 12
                or len(cameras) != 36 or any(tuple(camera['WH']) != SIZE for camera in cameras)):
            raise ValueError(f'{scan} must have exactly 36 native 1K views at {PITCHES}')
        for index, camera in enumerate(cameras):
            pose = np.asarray(camera['cam_from_world'])
            center = -pose[:, :3].T @ pose[:, 3]
            elevation = np.degrees(np.arcsin(center[1] / np.linalg.norm(center)))
            if not np.isclose(elevation, PITCHES[index // 12], atol=1e-5):
                raise ValueError(f'{scan}/{camera["name"]} has unexpected camera elevation {elevation}')
        records[scan] = dict(sha256=hashlib.sha256(source).hexdigest(), capture=capture)
    return records


def prepare_bounds(task):
    root, cache, scan, record = task
    target = cache / f'{scan}.json'
    if target.is_file():
        saved = json.loads(target.read_text())
        if saved['capture_sha256'] == record['sha256']:
            return scan
    cameras = record['capture']['cameras']
    masks = root / scan / 'masks'

    def perturb(mask, name):
        view = int(Path(name).stem.rsplit('_', 1)[-1])
        rng = np.random.default_rng([SEED, int(scan), view])
        radius = int(rng.integers(-3, 4))
        if radius:
            morphology = cv2.dilate if radius > 0 else cv2.erode
            length = 2 * abs(radius) + 1
            mask = Image.fromarray(morphology(np.asarray(mask), np.ones((length, length), dtype=np.uint8)))
        x, y = map(int, rng.integers(-2, 3, size=2))
        return mask.transform(mask.size, Image.Transform.AFFINE, (1, 0, x, 0, 1, y), fillcolor=0)

    clean = silhouette_hull_depth_ranges(cameras, masks)
    perturbed = silhouette_hull_depth_ranges(cameras, masks, mask_transform=perturb)
    write_json(dict(capture_sha256=record['sha256'], clean=clean, perturbed=perturbed), target)
    return scan


def selected_views(captures, updates):
    rng = np.random.default_rng(SEED)
    scans = list(dict.fromkeys(scan for scan, _ in captures.items))
    references = {scan: [[], [], []] for scan in scans}
    for scan, name in captures.items:
        references[scan][int(Path(name).stem.rsplit('_', 1)[-1]) // 12].append((scan, name))
    for groups in references.values():
        for group in groups:
            rng.shuffle(group)
        rng.shuffle(groups)
    needed = updates * BATCH * ACCUMULATION
    schedule = []
    for visit in range(36):
        for scan in rng.permutation(scans):
            schedule.append(references[str(scan)][visit % 3][visit // 3])
            if len(schedule) == needed:
                return schedule
    raise ValueError(f'Insufficient views for {updates} updates')


def boundary_pixels(valid):
    # Use the same Euclidean five-pixel band for supervision and evaluation.
    masks = valid[:, 0].cpu().numpy().astype(np.uint8)
    bands = [(cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 5) & (mask > 0)
             for mask in masks]
    return torch.from_numpy(np.stack(bands)[:, None]).to(valid.device)


@torch.inference_mode()
def evaluate(model, captures, ranges, *, variant='clean', save_depths=None):
    by_scan = {}
    for key in captures.items:
        scan, name = key
        current, sources, target, valid = captures.batch([key])
        output = predict_with_depth_range(model, current, sources, 0, ranges[scan][variant].get(name))
        prediction = output['depth_pred_s0_b1hw']
        if not torch.isfinite(prediction[valid]).all().item() or not (prediction[valid] > 0).all().item():
            raise RuntimeError(f'Invalid evaluation depth in {scan}/{name}')
        band = boundary_pixels(valid)
        residual = (prediction - target).abs() / target.clamp_min(1e-8)
        by_scan.setdefault(scan, []).append((residual[band].cpu().numpy(), residual[valid & ~band].cpu().numpy()))
        if save_depths is not None:
            folder = save_depths / scan / 'predictions'
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / f'{name}.npy', prediction[0, 0].cpu().numpy(), allow_pickle=False)

    def summarize(rows):
        contour = np.concatenate([outer for outer, _ in rows])
        interior = np.concatenate([inner for _, inner in rows])
        return dict(contour_absrel=float(contour.mean()), contour_p95=float(np.quantile(contour, .95)),
                    interior_absrel=float(interior.mean()), absrel=float((contour.sum(dtype=np.float64) +
                        interior.sum(dtype=np.float64)) / (len(contour) + len(interior))))

    return dict(overall=summarize([row for views in by_scan.values() for row in views]),
                by_scan={scan: summarize(rows) for scan, rows in by_scan.items()})


def train(args, captures, validation, ranges, model, normals, schedule, baseline):
    output = args.output
    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=5e-6, weight_decay=1e-4)
    progress = output / 'latest.pt'
    completed, history = 0, []
    best = float('inf')
    if progress.is_file():
        state = torch.load(progress, map_location='cpu', weights_only=True)
        if state['decoder'].keys() != trainable.keys():
            raise ValueError('Resume checkpoint has a different decoder parameter set')
        model.load_state_dict(state['decoder'], strict=False)
        optimizer.load_state_dict(state['optimizer'])
        completed, history, best = state['completed'], state['history'], state['best']
        torch.set_rng_state(state['cpu_rng'])
        del state

    start_time = time.monotonic()
    update_size = BATCH * ACCUMULATION
    counts = dict(requested=0, accepted=0, fallback=0, excluded_pixels=0, foreground_pixels=0)
    for update in range(completed, args.updates):
        optimizer.zero_grad(set_to_none=True)
        mean_loss = 0.0
        for micro in range(ACCUMULATION):
            offset = update * update_size + micro * BATCH
            keys = schedule[offset:offset + BATCH]
            current, sources, target, valid = captures.batch(keys)
            near = torch.where(valid, target, torch.inf).flatten(1).amin(dim=1)
            far = torch.where(valid, target, -torch.inf).flatten(1).amax(dim=1)
            minimum = near * (.5 + .5 * torch.rand(len(keys)).cuda())
            maximum = far * (1 + torch.rand(len(keys)).cuda())
            if args.variant != 'A':
                for index, (scan, name) in enumerate(keys):
                    rng = np.random.default_rng([SEED, offset + index])
                    if rng.random() >= .7:
                        continue
                    counts['requested'] += 1
                    style = 'clean' if rng.random() < .5 else 'perturbed'
                    interval = ranges[scan][style].get(name)
                    if interval is None:
                        counts['fallback'] += 1
                        continue
                    visible = target[index][valid[index]]
                    outside = int(((visible < interval[0]) | (visible > interval[1])).sum().item())
                    counts['foreground_pixels'] += visible.numel()
                    counts['excluded_pixels'] += outside
                    if outside > .005 * visible.numel():
                        counts['fallback'] += 1
                    else:
                        counts['accepted'] += 1
                        minimum[index], maximum[index] = interval
            current.update(min_depth=minimum, max_depth=maximum)
            predictions = model('train', current, sources, estimate_depth_range=False)
            weights = (1.0 + boundary_pixels(valid).float()) if args.variant == 'C' else None
            loss = depth_loss(predictions, target, valid, current, normals, weights)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite training loss at update {update + 1}')
            mean_loss += loss.item() / ACCUMULATION
            (loss / ACCUMULATION).backward()
        torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        done = update + 1
        if done % 10 == 0 or args.updates <= 2:
            print(f'{args.variant} {done}/{args.updates} loss={mean_loss:.6f} elapsed={time.monotonic()-start_time:.1f}s', flush=True)
        if done % 50 == 0 or done == args.updates:
            metrics = evaluate(model, validation, ranges)
            history.append(dict(update=done, clean=metrics, range_counts=counts))
            counts = dict.fromkeys(counts, 0)
            decoder = {name: value.detach().cpu() for name, value in trainable.items()}
            # Preserve interior quality when ranking models by contour accuracy.
            valid_interior = metrics['overall']['interior_absrel'] <= 1.02 * baseline['overall']['interior_absrel']
            score = metrics['overall']['contour_absrel'] if valid_interior else 1 + metrics['overall']['contour_absrel']
            if score < best:
                best = score
                atomic_save(dict(decoder=decoder, update=done, valid_interior=valid_interior), output / 'best_decoder.pt')
            atomic_save(dict(decoder=decoder, optimizer=optimizer.state_dict(), completed=done,
                             history=history, best=best, cpu_rng=torch.get_rng_state()), progress)
            print(f'{args.variant} validation {done}: {metrics["overall"]}', flush=True)
    chosen = torch.load(output / 'best_decoder.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(chosen['decoder'], strict=False)
    return dict(variant=args.variant, chosen_update=chosen['update'], passed_interior_limit=chosen['valid_interior'],
                history=history, baseline=baseline,
                clean=evaluate(model, validation, ranges, save_depths=output / 'mesh_inputs'),
                perturbed=evaluate(model, validation, ranges, variant='perturbed'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures', required=True, type=Path)
    parser.add_argument('--scan-list', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--variant', choices=('A', 'B', 'C'))
    parser.add_argument('--updates', type=int, default=200)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--baseline-only', action='store_true')
    args = parser.parse_args()
    scans = json.loads(args.scan_list.read_text())
    if len(scans) != len(set(scans)) or set(scans) & set(HELD_OUT):
        raise ValueError('Expected unique training scans disjoint from held-out scans')
    validation_only = (args.variant == 'A' or args.baseline_only) and not args.prepare
    use_scans = HELD_OUT if validation_only else [*HELD_OUT, *scans]
    records = capture_manifest(args.captures, use_scans)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            jobs = [(args.captures, args.cache, scan, record) for scan, record in records.items()]
            for index, _ in enumerate(workers.map(prepare_bounds, jobs), start=1):
                if index % 25 == 0 or index == len(jobs):
                    print(f'Prepared silhouette ranges for {index}/{len(jobs)} scans', flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if validation_only:
        for scan in HELD_OUT:
            prepare_bounds((args.captures, args.cache, scan, records[scan]))
    ranges = {scan: json.loads((args.cache / f'{scan}.json').read_text()) for scan in use_scans}
    if any(ranges[scan]['capture_sha256'] != records[scan]['sha256'] for scan in use_scans):
        raise ValueError('Cached silhouette ranges do not match the current capture list')
    settings = json.loads(args.config.read_text())['mvs']['hero']
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, options, state = load_model(settings, args.output)
    del state
    from mvsanywhere.utils.geometry_utils import NormalGenerator
    validation = Captures(args.captures, HELD_OUT, SIZE, options.matching_scale)
    if args.probe:
        validation.items = [validation.items[index] for index in (0, 12, 24)]
    baseline_path = args.output.parent / 'baseline.json'
    if not baseline_path.is_file():
        write_json(evaluate(model, validation, ranges, save_depths=args.output.parent/'baseline_mesh_inputs'), baseline_path)
    if args.baseline_only:
        return
    training = Captures(args.captures, scans, SIZE, options.matching_scale)
    schedule = selected_views(training, args.updates)
    manifest = dict(scans=scans, held_out=list(HELD_OUT), size=list(SIZE), elevations=PITCHES, views_per_scan=36,
                    source_checkpoint_sha256=settings['checkpoint_sha256'], schedule=schedule, variant=args.variant)
    path = args.output / 'manifest.json'
    if path.is_file() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError('Resume manifest differs from this run')
    write_json(manifest, path)
    baseline = json.loads(baseline_path.read_text())
    torch.manual_seed(SEED)
    result = train(args, training, validation, ranges, model, NormalGenerator(SIZE[1], SIZE[0]).cuda(), schedule, baseline)
    write_json(result, args.output / 'result.json')


if __name__ == '__main__':
    main()
