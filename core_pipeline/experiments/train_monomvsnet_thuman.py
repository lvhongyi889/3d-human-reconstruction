"""Fine-tune MonoMVSNet on the published CasDiffMVS THuman2.1 split."""

import argparse
from collections import defaultdict
import datetime
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import train_casdiffmvs_thuman as protocol


UPSTREAM_COMMIT = '04858189f0f69b9299750a7c5d2fd168c64086e7'
INITIAL_SHA = '823eaf210493d26866e3f7c8ea40dc49d2b8158cd6c2bcd6fef6bb3491665b70'
OPTIONS = dict(group_cor=True, group_cor_dim=[8, 8, 4, 4], inverse_depth=True,
               stage_splits=[8, 8, 4, 4], depth_interals_ratio=[.5, .5, .5, .5],
               max_h=1024, max_w=768)
EFFECTIVE_BATCH = 8
PILOT_UPDATES = 200
FULL_EPOCHS = 2


def verified_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value)):
            raise ValueError(f'Run metadata has changed: {path}')
    else:
        protocol.json_save(path, value)


class Captures(protocol.Captures):
    def batch(self, keys, device='cuda'):
        sample = super().batch(keys, device)
        bounds = torch.tensor([self.bounds[scan] for scan, _ in keys], dtype=torch.float32, device=device)
        raw = [image.mul(255).round().to(torch.uint8) for image in sample['imgs']]
        stages = ['stage4', 'stage3', 'stage2', 'stage1']
        return ((sample['imgs'], raw, sample['proj_matrices'], bounds),
                [sample['depth'][stage][:, None] for stage in stages],
                [sample['mask'][stage][:, None] for stage in stages])


def check_projection(data, keys):
    results = []
    for scan, name in keys:
        intrinsics, pose, sources = data.views[scan, name]
        _, depths, masks = data.batch([(scan, name)], device='cpu')
        y, x = np.nonzero(masks[0][0, 0].numpy())
        y, x = y[::64], x[::64]
        pixels = np.stack((x, y, np.ones_like(x))).astype(np.float64)
        points = np.linalg.solve(intrinsics, pixels) * depths[0][0, 0, y, x].numpy()
        world = np.linalg.solve(pose, np.vstack((points, np.ones(len(x)))))
        agreement = []
        for source in sources:
            src_k, src_pose, _ = data.views[scan, source]
            points_src = (src_pose @ world)[:3]
            z = points_src[2]
            projected = src_k @ points_src[:, z > 0]
            uu, vv = np.rint(projected[:2] / projected[2]).astype(np.int64)
            width, height = protocol.SIZE
            inside = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            _, src_depths, src_masks = data.batch([(scan, source)], device='cpu')
            u, v = uu[inside], vv[inside]
            valid = src_masks[0][0, 0, v, u].numpy()
            observed = src_depths[0][0, 0, v, u].numpy()[valid]
            predicted = z[z > 0][inside][valid]
            matches = int(np.count_nonzero(np.abs(observed - predicted) < .01))
            fraction = matches / max(len(observed), 1)
            if matches < 32 or fraction < .25:
                raise ValueError(f'Cross-view GT reprojection failed: {scan}/{name} -> {source}')
            agreement.append(dict(source=source, matched_points=matches, in_frame_foreground=len(observed),
                                  fraction_within_001=fraction))
        results.append(dict(scan=scan, reference=name, sources=agreement))
    return results


def load_model(args):
    commit = subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != UPSTREAM_COMMIT or protocol.sha(args.checkpoint) != INITIAL_SHA:
        raise ValueError('Unexpected MonoMVSNet source commit or initial checkpoint')
    if subprocess.check_output(['git', '-C', str(args.upstream), 'diff', 'HEAD', '--', 'models']):
        raise ValueError('MonoMVSNet model source differs from the pinned commit')
    sys.path.insert(0, str(args.upstream))
    import os
    os.chdir(args.upstream)
    assets = {'depth_anything_v2_vits.pth': '715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378',
              'TEED_model.pth': '0322caf70f588355aaaf59c2bf5872b21a4b7e9f679971a7a3bb1f69b56a01ba'}
    for name, digest in assets.items():
        if protocol.sha(args.upstream / 'pre_trained_weights' / name) != digest:
            raise ValueError(f'Unexpected prior asset: {name}')
    from models.monomvsnet import MonoMVSNet

    model = MonoMVSNet(**OPTIONS).cuda()
    weights = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['model']
    model.load_state_dict({key.removeprefix('module.'): value for key, value in weights.items()}, strict=True)
    return model


def encoder_parameter(name):
    return name.startswith(('feature.', 'vit_down.', 'transformer.'))


def train_mode(model, feature_trainable):
    model.train()
    for name, param in model.named_parameters():
        param.requires_grad_(False if name.startswith(('mono.', 'edge.')) else
                             (feature_trainable if encoder_parameter(name) else True))
    model.mono.eval()
    model.edge.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def loss_for(model, sample, variant, verify=False):
    inputs, depths, masks = sample
    outputs = model(*inputs)
    losses = []
    plain_losses = []
    for stage in range(1, 5):
        output = outputs[f'stage{stage}']
        target, valid = depths[4-stage][:, 0], masks[4-stage][:, 0]
        candidates = output['hypo_depth']
        probabilities = output['attn_weight']
        indices = (candidates - target[:, None]).abs().argmin(dim=1, keepdim=True)
        pixel_loss = -(probabilities + 1e-6).log().gather(1, indices)[:, 0]
        weights = valid.to(pixel_loss.dtype)
        plain_losses.append(((pixel_loss * weights).sum((1, 2)) /
                             (weights.sum((1, 2)) + 1e-6)).mean())
        if variant == 'B' and stage == 4:
            weights = weights * (1 + protocol.boundary(valid).to(weights.dtype))
        losses.append(((pixel_loss * weights).sum((1, 2)) /
                       (weights.sum((1, 2)) + 1e-6)).mean())
    if verify:
        from models.monomvsnet import bld_loss
        depth_ms = {f'stage{s}': depths[4-s][:, 0] for s in range(1, 5)}
        mask_ms = {f'stage{s}': masks[4-s][:, 0] for s in range(1, 5)}
        official = bld_loss(outputs, depth_ms, mask_ms, inverse_depth=True)[0]
        torch.testing.assert_close(torch.stack(plain_losses).sum(), official)
    return torch.stack(losses).sum()


def metric(sums):
    return dict(absrel=float(sums[3] / sums[0]), contour_absrel=float(sums[4] / max(sums[1], 1)),
                interior_absrel=float(sums[5] / max(sums[2], 1)), within_1pct=float(sums[6] / sums[0]),
                valid_fraction=1.)


@torch.inference_mode()
def evaluate(model, data, keys, label, predictions=None):
    model.eval()
    sums = defaultdict(lambda: np.zeros(7, dtype=np.float64))
    rows = []
    begin = time.monotonic()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for index, (scan, name) in enumerate(keys, 1):
            inputs, depths, masks = data.batch([(scan, name)])
            view_index = int(Path(name).stem.split('_')[-1])
            torch.manual_seed(123 + int(scan) * 100 + view_index)
            prediction = model(*inputs)['depth'][:, None]
            truth = depths[0][0, 0].cpu().numpy()
            valid = masks[0][0, 0].cpu().numpy()
            prediction = prediction[0, 0].float().cpu().numpy()
            if not (np.isfinite(prediction[valid]) & (prediction[valid] > 0)).all():
                raise FloatingPointError(f'Invalid evaluation depth: {scan}/{name}')
            relative = np.abs(prediction - truth) / np.maximum(truth, 1e-8)
            contour = (cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2,
                                             cv2.DIST_MASK_PRECISE) <= 5) & valid
            inner = valid & ~contour
            row = [valid.sum(), contour.sum(), inner.sum(), relative[valid].sum(dtype=np.float64),
                   relative[contour].sum(dtype=np.float64), relative[inner].sum(dtype=np.float64),
                   ((relative <= .01) & valid).sum()]
            sums[scan] += row
            if predictions is not None:
                rows.append(dict(scan=scan, reference=name, foreground_pixels=int(row[0]), **metric(row)))
                path = predictions / scan / (name + '.npy')
                path.parent.mkdir(parents=True, exist_ok=True)
                pending = path.with_suffix('.npy.tmp')
                with pending.open('wb') as stream:
                    np.save(stream, prediction, allow_pickle=False)
                pending.replace(path)
            if index % 144 == 0 or index == len(keys):
                print(f'{label} evaluation {index}/{len(keys)}', flush=True)
    by_scan = {scan: metric(row) for scan, row in sums.items()}
    macro = {key: float(np.mean([row[key] for row in by_scan.values()])) for key in next(iter(by_scan.values()))}
    result = dict(overall=macro, pixel_weighted=metric(sum(sums.values())), by_scan=by_scan,
                  reference_views=len(keys), seconds=time.monotonic()-begin)
    if predictions is not None:
        result['per_view'] = rows
    return result


def probe(args, groups):
    scans = groups['train'][:2]
    data = Captures(args.captures, scans, args.capture_receipt)
    keys = [(scans[ring % len(scans)], f'view_{ring * 12:03d}.png') for ring in range(3)]
    reprojection = check_projection(data, keys)
    trials = []
    for batch_size in (2, 1):
        protocol.seed_all()
        model = load_model(args)
        train_mode(model, True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        start = time.monotonic()
        trial = dict(batch_size=batch_size)
        try:
            for ring, key in enumerate(keys):
                train_mode(model, ring > 0)
                batch_keys = [key]
                if batch_size == 2:
                    batch_keys.append((scans[1 - ring % 2], key[1]))
                optimizer.zero_grad(set_to_none=True)
                loss = loss_for(model, data.batch(batch_keys), 'B', verify=True)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite native 1K probe loss')
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                parameter = next(p for p in model.reg.parameters() if p.requires_grad)
                before = parameter.detach().clone()
                optimizer.step()
                if torch.equal(before, parameter):
                    raise RuntimeError('Probe did not update the regularizer parameters')
            peak = torch.cuda.max_memory_reserved()
            trial.update(peak_reserved_mib=peak / 2**20, seconds=time.monotonic() - start,
                         loss=loss.item(), gradient_norm=grad.item(), safe=peak < min(.90 * total, free))
            if trial['safe']:
                with tempfile.TemporaryDirectory(dir=args.output) as folder:
                    path = Path(folder) / 'probe.pt'
                    expected = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                    protocol.save_checkpoint(path, dict(model=expected, optimizer=optimizer.state_dict()))
                    saved = torch.load(path, map_location='cpu', weights_only=True)
                    model.load_state_dict(saved['model'], strict=True)
                    optimizer.load_state_dict(saved['optimizer'])
                    if not all(torch.equal(value.cpu(), expected[key]) for key, value in model.state_dict().items()):
                        raise ValueError('Probe checkpoint round-trip changed model weights')
        except torch.OutOfMemoryError:
            trial.update(oom=True, safe=False)
        finally:
            del model, optimizer
            if 'loss' in locals():
                del loss
            torch.cuda.empty_cache()
        trials.append(trial)
        print('Native 1K probe ' + json.dumps(trial), flush=True)
        if trial.get('safe'):
            protocol.json_save(args.output / 'probe.json', dict(batch_size=batch_size, effective_batch=EFFECTIVE_BATCH,
                               precision='FP32 with TF32', width_height=list(protocol.SIZE),
                               results=trials, reprojection=reprojection, checkpoint_roundtrip=True,
                               probe_weights_discarded=True, official_loss_verified=True,
                               parameter_update_verified=True, pilot_and_full_backward_verified=True))
            return
    raise RuntimeError('Native 1K FP32 backward could not fit safely at batch 1')


def run_phase(args, model, training, validation, keys, baseline, variant, full):
    phase = 'full' if full else f'pilot_{variant}'
    folder = args.output / phase
    folder.mkdir(exist_ok=True)
    best_path = folder / 'best.ckpt'
    latest_path = folder / 'last.pt'
    per_epoch = math.ceil(len(training.items) / EFFECTIVE_BATCH)
    limit = per_epoch * FULL_EPOCHS if full else PILOT_UPDATES
    feature = [param for name, param in model.named_parameters() if encoder_parameter(name)]
    remaining = [param for name, param in model.named_parameters() if not encoder_parameter(name) and not name.startswith(('mono.', 'edge.'))]
    optimizer = torch.optim.AdamW([dict(params=feature, lr=0.), dict(params=remaining, lr=1e-5)], weight_decay=1e-4)
    done, stale, best_score, history = 0, 0, (True, float('inf')), []
    if latest_path.is_file():
        state = torch.load(latest_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        done, stale, best_score, history = (state[key] for key in ('update', 'stale', 'best_score', 'history'))
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        del state

    epoch_orders = {}
    print(f'{phase} starting at update {done}/{limit}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    for update in range(limit if full and stale >= 4 else done, limit):
        epoch, index = divmod(update, per_epoch)
        order_id = epoch + 1 if full else 0
        if order_id not in epoch_orders:
            epoch_orders[order_id] = protocol.schedule(training, order_id)
        refs = epoch_orders[order_id][index * EFFECTIVE_BATCH:(index + 1) * EFFECTIVE_BATCH]
        if full:
            if update < 100:
                scale = (update + 1) / 100
            else:
                scale = .1 + .45 * (1 + math.cos(math.pi * (update - 99) / (limit - 100)))
            optimizer.param_groups[0]['lr'] = 2e-6 * scale
            optimizer.param_groups[1]['lr'] = 1e-5 * scale

        start = time.monotonic()
        train_mode(model, full)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.
        for offset in range(0, len(refs), args.batch_size):
            micro = refs[offset:offset + args.batch_size]
            proportion = len(micro) / len(refs)
            loss = loss_for(model, training.batch(micro), variant)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss: {phase} update {update + 1}')
            (loss * proportion).backward()
            loss_sum += loss.item() * proportion
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        done = update + 1
        if done == 1 or done % 5 == 0:
            status = dict(phase=phase, variant=variant, update=done, total_updates=limit, loss=loss_sum,
                          gradient_norm=gradient.item(), seconds_per_update=time.monotonic()-start,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                          learning_rates=[group['lr'] for group in optimizer.param_groups])
            protocol.json_save(args.output / 'status.json', status)
            print(json.dumps(status), flush=True)

        check = done % (250 if full else 50) == 0 or done == limit
        if check:
            metrics = evaluate(model, validation, keys, f'{phase}_{done}')
            eligible = protocol.qualified(metrics, baseline)
            score = (not eligible, metrics['overall']['contour_absrel'])
            history.append(dict(update=done, qualified=eligible, metrics=metrics))
            if (eligible or not full) and score < best_score:
                best_score, stale = score, 0
                protocol.save_checkpoint(best_path, dict(model=model.state_dict(), update=done, metrics=metrics))
            else:
                stale += 1
            protocol.json_save(folder / 'history.json', history)
            print(f'{phase} validation {done}: {metrics["overall"]}, qualified={eligible}', flush=True)
        if check or done == 1 or done % (50 if full else 25) == 0:
            protocol.save_checkpoint(latest_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     update=done, stale=stale, best_score=best_score, history=history,
                                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
        if full and stale >= 4:
            print('Full training stopped after four validations without improvement', flush=True)
            break
    return best_path if best_path.exists() else None


def training_manifest(args, training, validation, monitor):
    return dict(upstream_commit=UPSTREAM_COMMIT, source_checkpoint_sha256=INITIAL_SHA,
                trainer_sha256=protocol.sha(__file__), data_loader_sha256=protocol.sha(protocol.__file__),
                split_sha256=protocol.SPLIT_SHA, capture_receipt_sha256=protocol.sha(args.capture_receipt),
                torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                seed=protocol.SEED, monitor=monitor, model_options=OPTIONS, batch_size=args.batch_size,
                effective_batch=EFFECTIVE_BATCH, width_height=list(protocol.SIZE), sources_per_reference=4,
                precision='FP32 with TF32', loss='four_stage_CE_final_contour_weight2_for_B', optimizer='AdamW', weight_decay=1e-4,
                gradient_clip=2., pilot_updates_each=PILOT_UPDATES, full_epochs=FULL_EPOCHS,
                full_updates=FULL_EPOCHS * math.ceil(len(training.items) / EFFECTIVE_BATCH),
                training_capture_hashes=training.hashes, validation_capture_hashes=validation.hashes)


def train(args, groups):
    args.batch_size = json.loads((args.output / 'probe.json').read_text())['batch_size']
    training = Captures(args.captures, groups['train'], args.capture_receipt)
    validation = Captures(args.captures, groups['validation'], args.capture_receipt)
    monitor = protocol.quick_keys(validation)
    manifest = training_manifest(args, training, validation, monitor)
    verified_json(args.output / 'manifest.json', manifest)
    result_path = args.output / 'result.json'
    if result_path.exists():
        return

    model = load_model(args)
    original = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    baseline_path = args.output / 'baseline.json'
    if not baseline_path.exists():
        protocol.json_save(args.output / 'status.json', dict(phase='baseline_validation', views=len(validation.items)))
        quick = evaluate(model, validation, monitor, 'baseline_monitor')
        full = evaluate(model, validation, validation.items, 'baseline_full')
        protocol.json_save(baseline_path, dict(quick=quick, full=full))
    baseline = json.loads(baseline_path.read_text())
    candidates = {}
    for variant in ('A', 'B'):
        protocol.seed_all()
        model.load_state_dict(original, strict=True)
        path = run_phase(args, model, training, validation, monitor, baseline['quick'], variant, full=False)
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'], strict=True)
        metrics_path = path.parent / 'full_validation.json'
        if not metrics_path.exists():
            protocol.json_save(metrics_path, evaluate(model, validation, validation.items, f'pilot_{variant}_full'))
        metrics = json.loads(metrics_path.read_text())
        candidates[variant] = dict(path=str(path), full_validation=metrics,
                                   qualified=protocol.qualified(metrics, baseline['full']))

    eligible = {variant: c for variant, c in candidates.items() if c['qualified']}
    if not eligible:
        protocol.json_save(args.output / 'status.json', dict(phase='no_pilot_improvement'))
        protocol.json_save(result_path, dict(status='no_pilot_improvement', candidates=candidates, test_evaluated=False))
        return
    selected = min(eligible, key=lambda variant: eligible[variant]['full_validation']['overall']['contour_absrel'])
    protocol.json_save(args.output / 'pilot_selection.json', dict(selected=selected, candidates=candidates))
    chosen = Path(eligible[selected]['path'])
    metrics = eligible[selected]['full_validation']
    model.load_state_dict(torch.load(chosen, map_location='cpu', weights_only=True)['model'], strict=True)
    protocol.seed_all()
    full_best = run_phase(args, model, training, validation, validation.items, baseline['full'], selected, full=True)
    if full_best is not None:
        full_metrics = torch.load(full_best, map_location='cpu', weights_only=True)['metrics']
        if full_metrics['overall']['contour_absrel'] < metrics['overall']['contour_absrel']:
            chosen, metrics = full_best, full_metrics

    target = args.output / 'monomvsnet_thuman_1k_best.ckpt'
    weights = torch.load(chosen, map_location='cpu', weights_only=True)['model']
    protocol.save_checkpoint(target, dict(model=weights, validation=metrics, training_metadata=manifest,
                             selected_from=str(chosen)))
    model.load_state_dict(torch.load(target, map_location='cpu', weights_only=True)['model'], strict=True)
    protocol.json_save(result_path, dict(status='completed', checkpoint=str(target), sha256=protocol.sha(target),
                       variant=selected, validation=metrics, baseline=baseline['full'], test_evaluated=False))
    protocol.json_save(args.output / 'status.json', dict(phase='training_completed', selected_from=str(chosen)))


def test(args, groups):
    training = json.loads((args.output / 'result.json').read_text())
    if training['status'] == 'no_pilot_improvement':
        print('No pilot passed the full validation criteria. Test was not evaluated.', flush=True)
        return
    if args.test_captures is None:
        raise ValueError('A separate test capture directory is required')
    result = args.output / 'test'
    result.mkdir(exist_ok=True)
    checkpoint = Path(training['checkpoint'])
    if protocol.sha(checkpoint) != training['sha256']:
        raise ValueError('Frozen checkpoint checksum mismatch')
    frozen = dict(fine_tuned_sha256=training['sha256'], official_sha256=INITIAL_SHA,
                  training_manifest_sha256=protocol.sha(args.output / 'manifest.json'),
                  evaluator_sha256=protocol.sha(__file__), data_loader_sha256=protocol.sha(protocol.__file__),
                  test_split_sha256=protocol.SPLIT_SHA['test'], capture_receipt_sha256=protocol.sha(args.capture_receipt),
                  seed_policy='123 + scan_id * 100 + view_id', depth_units='camera Z in body-height units')
    verified_json(result / 'frozen_manifest.json', frozen)
    data = Captures(args.test_captures, groups['test'], args.capture_receipt)
    if len(data.items) != 2016:
        raise ValueError('Expected 2016 independent test references')
    model = load_model(args)
    reports = {}
    for name in ('official', 'fine_tuned'):
        folder = result / name
        if name == 'fine_tuned':
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'], strict=True)
        metrics_path = folder / 'metrics.json'
        if not metrics_path.exists():
            predictions = folder / 'predictions'
            pixels = math.prod(protocol.SIZE)
            total = len(data.items) * (pixels * 4 + 4096)
            existing = sum(p.stat().st_size for p in predictions.glob('*/*.npy'))
            if shutil.disk_usage(result).free < total - existing + 256 * 2**20:
                raise RuntimeError('Insufficient disk space for raw test predictions')
            protocol.json_save(args.output / 'status.json', dict(phase='test', model=name, views=len(data.items)))
            protocol.json_save(metrics_path, evaluate(model, data, data.items, f'test_{name}', predictions))
        reports[name] = json.loads(metrics_path.read_text())
    baseline, tuned = reports['official']['overall'], reports['fine_tuned']['overall']
    keys = ('absrel', 'contour_absrel', 'interior_absrel')
    reduction = {key: 100 * (1 - tuned[key] / baseline[key]) if baseline[key] else None for key in keys}
    protocol.json_save(result / 'result.json', dict(status='completed', test_scans=len(groups['test']),
                       views_per_model=len(data.items), official=baseline, fine_tuned=tuned,
                       relative_reduction_pct=reduction, completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    protocol.json_save(args.output / 'status.json', dict(phase='test_completed', test_scans=len(groups['test'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('probe', 'train', 'test'))
    for name in ('captures', 'splits', 'capture-receipt', 'upstream', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--test-captures', type=Path)
    args = parser.parse_args()
    for name in ('captures', 'splits', 'capture_receipt', 'upstream', 'checkpoint', 'output', 'test_captures'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    protocol.seed_all()
    groups = protocol.splits(args.splits)
    {'probe': probe, 'train': train, 'test': test}[args.mode](args, groups)


if __name__ == '__main__':
    main()
