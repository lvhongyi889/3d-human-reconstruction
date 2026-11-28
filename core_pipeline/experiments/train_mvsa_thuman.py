"""Fine-tune official MVSA Hero on the exact CasDiffMVS 441/56/56 split.

Only train and validation captures are opened. Fixed capture depth ranges and
pixel centers are shared across training and evaluation. Run --probe first.
"""

import argparse
import gc
import io
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback
import zlib

import cv2
import numpy as np
from PIL import Image
import torch

import train_casdiffmvs_thuman as protocol
import train_hero_thuman as hero_training


SEED = protocol.SEED
SIZE = protocol.SIZE
EFFECTIVE_BATCH = 8
OFFICIAL_SHA = '00878bab903b1d384cd6bb9ea092e247a9036d429cb8bcc3d6dcbb81f67e556d'


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


class Captures(hero_training.Captures):
    def __init__(self, root, scans, receipts, matching_scale):
        # Reuse all CasDiffMVS native-resolution, metadata-hash and source checks,
        # but use Hero's unshifted K: its backprojector samples centers at x+.5.
        self.audit = protocol.Captures(root, scans, receipts)
        super().__init__(root, scans, SIZE, matching_scale)
        self.bounds = self.audit.bounds
        self.hashes = self.audit.hashes
        if self.items != self.audit.items:
            raise ValueError('Hero and CasDiffMVS reference tuples differ')

    def image(self, key):
        rgb = self.audit.rgb(*key)
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)
        return {**self.views[key], 'image_b3hw': (image - hero_training.MEAN) / hero_training.STD}

    def depth(self, key):
        path = self.depth_paths[key]
        raw = io.BytesIO(zlib.decompress(path.read_bytes())) if path.suffix == '.z' else path
        array = np.load(raw, allow_pickle=False)
        if array.shape != SIZE[::-1] or array.dtype != np.float32:
            raise ValueError(f'Depth must be native float32 1K: {key}')
        return torch.from_numpy(array)[None]

    def batch(self, keys):
        current, sources, depth, valid = super().batch(keys)
        masks = []
        for scan, name in keys:
            with Image.open(self.root / scan / 'masks' / (name + '.png')) as image:
                if image.size != SIZE:
                    raise ValueError(f'Non-native mask size: {scan}/{name}')
                masks.append(np.asarray(image) > 0)
        valid &= torch.from_numpy(np.stack(masks)[:, None]).to(valid.device)
        limits = torch.tensor([self.bounds[scan] for scan, _ in keys], device=depth.device)
        if not torch.isfinite(depth).all() or not valid.flatten(1).any(1).all():
            raise ValueError(f'Invalid depth supervision: {keys}')
        near, far = limits[:, 0, None, None, None], limits[:, 1, None, None, None]
        if (((depth < near) | (depth > far)) & valid).any():
            raise ValueError(f'GT outside declared search range: {keys}')
        current['min_depth'], current['max_depth'] = limits[:, 0], limits[:, 1]
        return current, sources, depth, valid


def audit_depths(data, output):
    """Check every train/validation target once before model selection."""
    target = output / 'depth_audit.json'
    manifest = {'capture_hashes': data.hashes, 'views': len(data.items)}
    if target.exists():
        saved = json.loads(target.read_text())
        if saved['manifest'] != manifest:
            raise ValueError('Depth audit manifest changed')
        return
    pixels = 0
    for index, (scan, name) in enumerate(data.items):
        depth = data.depth((scan, name))[0].numpy()
        with Image.open(data.root / scan / 'masks' / (name + '.png')) as image:
            mask = np.asarray(image) > 0
        if depth.shape != SIZE[::-1] or mask.shape != depth.shape or not np.isfinite(depth).all():
            raise ValueError(f'Invalid target: {scan}/{name}')
        valid = mask & (depth > 0)
        values = depth[valid]
        near, far = data.bounds[scan]
        if not len(values) or (values < near).any() or (values > far).any():
            raise ValueError(f'Invalid range/supervision: {scan}/{name}')
        pixels += len(values)
        if (index + 1) % 1000 == 0:
            print(f'Depth audit {index+1}/{len(data.items)}', flush=True)
    protocol.json_save(target, dict(manifest=manifest, valid_pixels=pixels))


def parameters(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def decoder_state(model):
    return {name: value.detach().cpu().clone() for name, value in parameters(model).items()}


def restore_decoder(model, state):
    if state.keys() != parameters(model).keys():
        raise ValueError('Trainable parameter set changed')
    with torch.no_grad():
        for name, value in parameters(model).items():
            value.copy_(state[name])


def train_mode(model):
    model.eval()
    model.depth_decoder.train()
    model.depth_decoder.sky_convs.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def forward(model, current, sources):
    # phase='test' disables the upstream feature-flip augmentation while keeping
    # autograd enabled in training. Use the same matching path for both phases.
    return model('test', current, sources, estimate_depth_range=False,
                 num_refinement_steps=0, unbatched_matching_encoder_forward=True)


def loss_for(model, data, keys, normals, variant):
    current, sources, depth, valid = data.batch(keys)
    output = forward(model, current, sources)
    prediction = output['depth_pred_s0_b1hw']
    if prediction.shape != depth.shape or not (torch.isfinite(prediction) & (prediction > 0)).all():
        raise FloatingPointError('Invalid native-1K prediction')
    weights = None
    if variant == 'B':
        weights = 1 + protocol.boundary(valid[:, 0])[:, None].float()
    loss = hero_training.depth_loss(output, depth, valid, current, normals, weights)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite training loss')
    with torch.no_grad():
        relative = ((prediction - depth).abs() / depth.clamp_min(1e-8))[valid].mean().item()
    return loss, relative


@torch.inference_mode()
def evaluate(model, data, keys, label, output=None, predictions=None):
    model.eval()
    sums = {}
    begin = time.monotonic()
    with torch.random.fork_rng(devices=[0]):
        for index, (scan, name) in enumerate(keys):
            current, sources, truth, valid = data.batch([(scan, name)])
            prediction = forward(model, current, sources)['depth_pred_s0_b1hw']
            if prediction.shape != truth.shape or not (torch.isfinite(prediction) & (prediction > 0)).all():
                raise FloatingPointError(f'Invalid evaluation output: {scan}/{name}')
            if predictions is not None:
                folder = predictions / scan
                folder.mkdir(parents=True, exist_ok=True)
                buffer = io.BytesIO()
                np.save(buffer, prediction[0, 0].cpu().numpy().astype(np.float32), allow_pickle=False)
                (folder / (name+'.npy.z')).write_bytes(zlib.compress(buffer.getvalue(), level=1))
            relative = (prediction - truth).abs() / truth.clamp_min(1e-8)
            band = protocol.boundary(valid[:, 0])[:, None]
            inner = valid & ~band
            row = np.array([valid.sum().item(), band.sum().item(), inner.sum().item(),
                relative[valid].sum(dtype=torch.float64).item(),
                relative[band].sum(dtype=torch.float64).item(),
                relative[inner].sum(dtype=torch.float64).item(),
                ((relative <= .01) & valid).sum().item()], dtype=np.float64)
            sums[scan] = sums.get(scan, np.zeros(7, dtype=np.float64)) + row
            if (index + 1) % 144 == 0:
                status = dict(phase=label, evaluated=index+1, total=len(keys),
                              elapsed_seconds=time.monotonic()-begin)
                if output:
                    protocol.json_save(output/'evaluation_status.json', status)
                print(json.dumps(status), flush=True)

    def metrics(row):
        if min(row[:3]) <= 0:
            raise ValueError('Empty evaluation region')
        return dict(absrel=float(row[3]/row[0]), contour_absrel=float(row[4]/row[1]),
                    interior_absrel=float(row[5]/row[2]), within_1pct=float(row[6]/row[0]), valid_fraction=1.)
    by_scan = {scan: metrics(row) for scan, row in sums.items()}
    macro = {key: float(np.mean([row[key] for row in by_scan.values()]))
             for key in next(iter(by_scan.values()))}
    return dict(overall=macro, pixel_weighted=metrics(sum(sums.values())), by_scan=by_scan,
                reference_views=len(keys), seconds=time.monotonic()-begin)


def random_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_random(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])


def run_phase(args, model, data, validation, monitor, baseline, normals, variant, phase, updates):
    output = args.output / phase
    output.mkdir(exist_ok=True)
    optimizer = torch.optim.AdamW(parameters(model).values(), lr=5e-6, weight_decay=1e-4)
    progress, best_path = output/'last.pt', output/'best_decoder.pt'
    full = phase == 'full'
    start, best, stale, history = 0, float('inf'), 0, []
    if progress.exists():
        saved = torch.load(progress, map_location='cpu', weights_only=False)
        if saved['phase'] != phase or saved['variant'] != variant or saved['total_updates'] != updates:
            raise ValueError('Resume phase configuration differs')
        restore_decoder(model, saved['decoder'])
        optimizer.load_state_dict(saved['optimizer'])
        start, best, stale, history = saved['update'], saved['best'], saved['stale'], saved['history']
        restore_random(saved['random'])
        del saved
    per_epoch = math.ceil(len(data.items)/EFFECTIVE_BATCH)
    orders = {}
    begin = time.monotonic()
    done = start
    for update in range(start, updates):
        if full and stale >= 4:
            break
        epoch, step = divmod(update, per_epoch)
        order_epoch = epoch+1 if full else 0
        if order_epoch not in orders:
            orders[order_epoch] = protocol.schedule(data, order_epoch)
        keys = orders[order_epoch][step*EFFECTIVE_BATCH:(step+1)*EFFECTIVE_BATCH]
        if not keys:
            raise RuntimeError('Empty update group')
        lr = 5e-6
        if full:
            decay = .1 + .9*.5*(1+math.cos(math.pi*update/max(updates-1, 1)))
            lr *= min(1., (update+1)/100)*decay
        optimizer.param_groups[0]['lr'] = lr
        train_mode(model)
        optimizer.zero_grad(set_to_none=True)
        mean_loss, mean_relative = 0., 0.
        started = time.monotonic()
        for offset in range(0, len(keys), args.batch_size):
            micro = keys[offset:offset+args.batch_size]
            loss, relative = loss_for(model, data, micro, normals, variant)
            weight = len(micro)/len(keys)
            (loss*weight).backward()
            mean_loss += loss.item()*weight
            mean_relative += relative*weight
            del loss
        grad = torch.nn.utils.clip_grad_norm_(parameters(model).values(), 1., error_if_nonfinite=True)
        optimizer.step()
        done = update+1
        if done == 1 or done % 5 == 0:
            status = dict(phase=phase, variant=variant, update=done, total_updates=updates,
                loss=mean_loss, training_absrel=mean_relative, gradient_norm=float(grad), lr=lr,
                seconds_per_update=time.monotonic()-started, elapsed_seconds=time.monotonic()-begin,
                gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            protocol.json_save(args.output/'status.json', status)
            print(json.dumps(status), flush=True)
        check = done % (250 if full else 50) == 0 or done == updates
        if check:
            metrics = evaluate(model, validation, validation.items if full else monitor, phase, args.output)
            acceptable = protocol.qualified(metrics, baseline)
            history.append(dict(update=done, metrics=metrics, acceptable=acceptable))
            score = metrics['overall']['contour_absrel'] if acceptable else float('inf')
            if score < best:
                best, stale = score, 0
                hero_training.atomic_save(dict(decoder=decoder_state(model), update=done,
                    metrics=metrics, variant=variant, phase=phase), best_path)
            else:
                stale += 1
            protocol.json_save(output/'history.json', history)
            print(f'{phase} validation {done}: {metrics["overall"]}, acceptable={acceptable}', flush=True)
        if check or done % (50 if full else 25) == 0:
            hero_training.atomic_save(dict(decoder=decoder_state(model), optimizer=optimizer.state_dict(),
                update=done, total_updates=updates, phase=phase, variant=variant, best=best, stale=stale,
                history=history, random=random_state()), progress)
    protocol.json_save(output/'completed.json', dict(updates=done,
                       early_stopped=full and stale >= 4, qualified_checkpoint=best_path.exists()))
    del optimizer
    gc.collect()
    return best_path if best_path.exists() else None


def load(args):
    settings = json.loads(args.config.read_text())['mvs']['hero']
    if settings.get('checkpoint_sha256', OFFICIAL_SHA) != OFFICIAL_SHA:
        raise ValueError('Only official Hero initialization is permitted')
    return hero_training.load_model(settings, args.output)


def probe(args, groups):
    results = []
    for batch_size in (2, 1):
        seed_all()
        model, options, _ = load(args)
        from mvsanywhere.utils.geometry_utils import NormalGenerator
        normals = NormalGenerator(SIZE[1], SIZE[0]).cuda()
        data = Captures(args.captures, groups['train'][:2], args.capture_receipt, options.matching_scale)
        optimizer = torch.optim.AdamW(parameters(model).values(), lr=5e-6, weight_decay=1e-4)
        train_mode(model)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        try:
            before = next(iter(parameters(model).values())).detach().clone()
            for step in range(2):
                keys = [(groups['train'][i % 2], f'view_{step*12:03d}.png') for i in range(batch_size)]
                optimizer.zero_grad(set_to_none=True)
                loss, relative = loss_for(model, data, keys, normals, 'B')
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(parameters(model).values(), 1., error_if_nonfinite=True)
                optimizer.step()
                del loss
            changed = not torch.equal(before, next(iter(parameters(model).values())))
            if not changed:
                raise RuntimeError('Probe did not update decoder weights')
            peak = torch.cuda.max_memory_reserved()
            safe = peak < .85*torch.cuda.get_device_properties(0).total_memory
            results.append(dict(batch_size=batch_size, safe=safe, peak_reserved_mib=peak/2**20,
                                seconds=time.monotonic()-started, training_absrel=relative,
                                gradient_norm=float(grad), decoder_weights_updated=changed))
        except torch.OutOfMemoryError:
            safe = False
            results.append(dict(batch_size=batch_size, oom=True, safe=False))
        finally:
            del model, normals, optimizer, data
            gc.collect()
            torch.cuda.empty_cache()
        if safe:
            protocol.json_save(args.output/'probe.json', dict(batch_size=batch_size,
                effective_batch=8, results=results, precision='FP32 with TF32',
                width_height=list(SIZE), probe_weights_discarded=True,
                source_checkpoint_sha256=OFFICIAL_SHA, trainer_sha256=protocol.sha(__file__)))
            return
    raise RuntimeError('No safe native-1K microbatch size')


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_all()
    groups = protocol.splits(args.splits)
    if args.probe:
        return probe(args, groups)
    probe_result = json.loads((args.output/'probe.json').read_text())
    if probe_result['trainer_sha256'] != protocol.sha(__file__):
        raise ValueError('Trainer changed after backward probe')
    args.batch_size = probe_result['batch_size']
    model, options, base_state = load(args)
    from mvsanywhere.utils.geometry_utils import NormalGenerator
    normals = NormalGenerator(SIZE[1], SIZE[0]).cuda()
    training = Captures(args.captures, groups['train'], args.capture_receipt, options.matching_scale)
    validation = Captures(args.captures, groups['validation'], args.capture_receipt, options.matching_scale)
    monitor = protocol.quick_keys(validation)
    manifest = dict(model='MVSA Hero', seed=SEED, splits=groups, split_sha256=protocol.SPLIT_SHA,
        source_checkpoint_sha256=OFFICIAL_SHA, source_commit=hero_training.COMMIT,
        trainer_sha256=protocol.sha(__file__),
        helper_sha256={Path(p).name: protocol.sha(p) for p in
            [hero_training.__file__, protocol.__file__, Path(hero_training.__file__).parents[1]/'hero.py']},
        width_height=list(SIZE), views_per_scan=36, source_views=4, native_resolution=True,
        batch_size=args.batch_size, effective_batch=8, precision='FP32 with TF32',
        optimizer='AdamW', learning_rate=5e-6, weight_decay=1e-4, gradient_clip=1.,
        trainable=list(parameters(model)), trainable_parameters=sum(p.numel() for p in parameters(model).values()),
        batchnorm='frozen running statistics', feature_flip=False,
        loss='four-scale logL1 + gradient/6 + 0.1*cosine normal; B doubles logL1 contour weight',
        depth_range='fixed capture.depth_bounds in training and evaluation; no automatic refinement',
        raster_pixel_center=.5, matching_scale=options.matching_scale,
        depth_bins=options.matching_num_depth_bins, metric_policy='scan macro; foreground inner 5px contour',
        monitor=monitor, pilot_updates_each=200, full_epochs=2,
        full_updates=2*math.ceil(len(training.items)/8),
        warmup_updates=100, cosine_final_lr_fraction=.1, full_validation_interval=250,
        early_stop_checks=4, training_capture_hashes=training.hashes,
        validation_capture_hashes=validation.hashes, test_assets_loaded=False,
        pointr_outputs_used=False, forbidden_scan_ids='0553 and above', gpu=torch.cuda.get_device_name())
    path = args.output/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError('Refusing resume under a different experiment manifest')
    protocol.json_save(path, manifest)
    print(f'Training {len(training.items)} tuples, validation {len(validation.items)}, '
          f'{manifest["trainable_parameters"]:,} trainable parameters', flush=True)
    for label, data in [('train', training), ('validation', validation)]:
        folder = args.output/('audit_'+label)
        folder.mkdir(exist_ok=True)
        audit_depths(data, folder)
    baseline_path = args.output/'baseline.json'
    if not baseline_path.exists():
        quick = evaluate(model, validation, monitor, 'baseline_monitor', args.output)
        full = evaluate(model, validation, validation.items, 'baseline_full', args.output)
        protocol.json_save(baseline_path, dict(quick=quick, full=full))
    baseline = json.loads(baseline_path.read_text())
    initial = decoder_state(model)
    candidates = {}
    for variant in ('A', 'B'):
        restore_decoder(model, initial)
        seed_all()
        best = run_phase(args, model, training, validation, monitor, baseline['quick'], normals,
                         variant, 'pilot_'+variant, 200)
        if best:
            restore_decoder(model, torch.load(best, map_location='cpu', weights_only=True)['decoder'])
            metrics = evaluate(model, validation, validation.items, 'pilot_'+variant+'_full', args.output)
            protocol.json_save(best.parent/'full_validation.json', metrics)
            if protocol.qualified(metrics, baseline['full']):
                candidates[variant] = dict(path=str(best), metrics=metrics)
    if not candidates:
        protocol.json_save(args.output/'result.json', dict(status='no_pilot_improvement',
            selected='official', baseline=baseline['full'], test_evaluated=False))
        return
    selected = min(candidates, key=lambda v: candidates[v]['metrics']['overall']['contour_absrel'])
    protocol.json_save(args.output/'pilot_selection.json', dict(selected=selected, candidates=candidates))
    restore_decoder(model, torch.load(candidates[selected]['path'], map_location='cpu', weights_only=True)['decoder'])
    seed_all()
    best = run_phase(args, model, training, validation, monitor, baseline['full'], normals,
                     selected, 'full', manifest['full_updates'])
    chosen = Path(candidates[selected]['path'])
    if best:
        metrics = torch.load(best, map_location='cpu', weights_only=True)['metrics']
        if metrics['overall']['contour_absrel'] < candidates[selected]['metrics']['overall']['contour_absrel']:
            chosen = best
    restore_decoder(model, torch.load(chosen, map_location='cpu', weights_only=True)['decoder'])
    final = evaluate(model, validation, validation.items, 'final_validation', args.output)
    # Keep official projection grids; runtime grids depend on the last image size.
    base_state.update(decoder_state(model))
    target = args.output/'mvsa_thuman_1k_best.ckpt'
    hero_training.atomic_save(dict(state_dict=base_state, hyper_parameters={'opts': options, 'args': None},
        training_metadata=manifest, validation=final, selected_from=str(chosen)), target)
    key = validation.items[0]
    model.eval()
    with torch.inference_mode():
        cur, src, _, _ = validation.batch([key])
        reference = forward(model, cur, src)['depth_pred_s0_b1hw'].cpu()
    del model, base_state, normals, initial, cur, src
    gc.collect()
    torch.cuda.empty_cache()
    # Rebuild from official options and strictly load the complete exported state.
    model, _, _ = load(args)
    exported = torch.load(target, map_location='cpu', weights_only=False, mmap=True)
    model.load_state_dict(exported['state_dict'], strict=True)
    del exported
    model.eval()
    with torch.inference_mode():
        cur, src, _, _ = validation.batch([key])
        actual = forward(model, cur, src)['depth_pred_s0_b1hw'].cpu()
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
    protocol.json_save(args.output/'result.json', dict(status='completed', variant=selected,
        checkpoint=str(target), sha256=protocol.sha(target), validation=final, baseline=baseline['full'],
        export_strict_load_verified=True, export_predictions_verified=True, test_evaluated=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['captures', 'splits', 'capture-receipt', 'config', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--probe', action='store_true')
    arguments = parser.parse_args()
    try:
        main(arguments)
    except Exception:
        arguments.output.mkdir(parents=True, exist_ok=True)
        protocol.json_save(arguments.output/'FAILED.json', dict(traceback=traceback.format_exc()))
        raise
