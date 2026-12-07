"""Train CasDiffMVS on the approved native-1K THuman scan split."""

import argparse
from collections import OrderedDict
import hashlib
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
import torch.nn.functional as F


SEED = 20261128
SIZE = (768, 1024)
INITIAL_SHA = 'ffb694f960ebf05d221adb7cfee6b483bdb322bcd6b9598ad48c6776d1243fdf'
SPLIT_SHA = dict(train='d1dde3c4eb7ca1f9636411b2a82a479a641737b37ecebdcf99b2e18a50a42c38',
                 validation='3fdc2277b2bff57a11d8d5f5a533e79939d44fafba7beb0996985e3f20c567cb',
                 test='0daee77cd39f52b6db172bd2d0a7b27ad62296d2d824081a1d269f9527fc0b6c')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def splits(folder):
    result = {}
    for name, checksum in SPLIT_SHA.items():
        path = folder / (name + '.json')
        if sha(path) != checksum:
            raise ValueError(f'Unapproved {name} split')
        result[name] = json.loads(path.read_text())
    groups = [set(value) for value in result.values()]
    if [len(value) for value in result.values()] != [441, 56, 56]:
        raise ValueError('Unexpected split sizes')
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('Overlapping splits')
    if set.union(*groups) != {f'{n:04d}' for n in range(553)}:
        raise ValueError('Data scope must be 0000 through 0552 only')
    return result


def model_options():
    return argparse.Namespace(numdepth_initial=48, numdepth=384, scale=[0., .125, .025],
        timesteps=[1000, 1000, 1000], sampling_timesteps=[0, 1, 1], ddim_eta=[0., 1., 1.],
        stage_iters=[1, 3, 3], cost_dim_stage=[4, 4, 4], CostNum=[0, 4, 4],
        hidden_dim=[0, 32, 20], context_dim=[32, 32, 16], unet_dim=[0, 16, 8],
        min_radius=.125, max_radius=8, conf_weight=.05)


class Captures:
    def __init__(self, root, scans, receipts):
        self.root = root
        self.items = []
        self.views = {}
        self.bounds = {}
        self.hashes = {}
        self.cache = OrderedDict()
        expected_hashes = json.loads(receipts.read_text())['capture_metadata_sha256']
        for scan in scans:
            path = root / scan / 'capture.json'
            digest = sha(path)
            if digest != expected_hashes[scan]:
                raise ValueError(f'Capture checksum mismatch: {scan}')
            capture = json.loads(path.read_text())
            cameras = capture['cameras']
            if (capture['sample'] != scan or capture['raster_pixel_center'] != .5
                    or capture['elevation_degrees'] != [-25, 0, 25] or len(cameras) != 36):
                raise ValueError(f'Invalid capture: {scan}')
            by_name = {camera['name']: camera for camera in cameras}
            expected = {f'view_{index:03d}.png' for index in range(36)}
            if set(by_name) != expected or set(capture['sources']) != expected:
                raise ValueError(f'Invalid view names: {scan}')
            for camera in cameras:
                name = camera['name']
                sources = capture['sources'][name]
                if (camera['WH'] != list(SIZE) or len(set(sources)) != 4
                        or not set(sources) <= expected - {name}):
                    raise ValueError(f'Invalid input group: {scan}/{name}')
                for group, suffix in [('images', ''), ('masks', '.png'), ('gt_depth', '.npy.z')]:
                    asset = root / scan / group / (name + suffix)
                    if not asset.is_file() or asset.stat().st_size == 0:
                        raise FileNotFoundError(asset)
                K = np.array(camera['K'], dtype=np.float32)
                K[:2, 2] -= .5  # Capture pixel centers -> CasDiffMVS integer pixel centers.
                pose = np.eye(4, dtype=np.float32)
                pose[:3] = camera['cam_from_world']
                self.views[scan, name] = (K, pose, sources)
                self.items.append((scan, name))
            near, far = capture['depth_bounds']
            if not 0 < near < far:
                raise ValueError(f'Invalid search range: {scan}')
            self.bounds[scan] = (near, far)
            self.hashes[scan] = digest

    def rgb(self, scan, name):
        key = scan, name
        if key not in self.cache:
            with Image.open(self.root / scan / 'images' / name) as image:
                if image.size != SIZE:
                    raise ValueError(f'RGB is not native 1K: {key}')
                self.cache[key] = np.asarray(image.convert('RGB')).copy()
            if len(self.cache) > 96:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def batch(self, keys, device='cuda'):
        images, matrices, targets, validity, ranges = [], [], [], [], []
        for scan, name in keys:
            near, far = self.bounds[scan]
            names = [name, *self.views[scan, name][2]]
            images.append(np.stack([self.rgb(scan, view).transpose(2, 0, 1) for view in names]))
            projection = np.zeros((5, 2, 4, 4), dtype=np.float32)
            for index, view in enumerate(names):
                K, pose, _ = self.views[scan, view]
                projection[index, 0] = pose
                projection[index, 1, :3, :3] = K
            matrices.append(projection)
            path = self.root / scan / 'gt_depth' / (name + '.npy.z')
            target = np.load(io.BytesIO(zlib.decompress(path.read_bytes())), allow_pickle=False)
            with Image.open(self.root / scan / 'masks' / (name + '.png')) as image:
                mask = np.asarray(image) > 0
            if target.shape != SIZE[::-1] or mask.shape != target.shape:
                raise ValueError(f'Invalid target shape: {scan}/{name}')
            valid = np.isfinite(target) & (target > 0) & mask
            if not valid.any() or not np.isfinite(target).all():
                raise ValueError(f'Invalid target values: {scan}/{name}')
            if ((target[valid] < near) | (target[valid] > far)).any():
                raise ValueError(f'GT is outside declared search range: {scan}/{name}')
            targets.append(np.where(valid, target, 0).astype(np.float32))
            validity.append(valid)
            ranges.append(np.linspace(1 / far, 1 / near, 384, dtype=np.float32))
        image_tensor = torch.from_numpy(np.stack(images)).to(device).float().div_(255)
        projections = torch.from_numpy(np.stack(matrices)).to(device)
        target = torch.from_numpy(np.stack(targets)).to(device)
        valid = torch.from_numpy(np.stack(validity)).to(device)
        pms, dms, mms = {}, {}, {}
        for stage, factor in enumerate((.125, .25, .5, 1.), 1):
            key = f'stage{stage}'
            pms[key] = projections.clone()
            pms[key][:, :, 1, :2] *= factor
            shape = (int(SIZE[1] * factor), int(SIZE[0] * factor))
            dms[key] = F.interpolate(target[:, None], size=shape, mode='nearest')[:, 0]
            mms[key] = F.interpolate(valid[:, None].float(), size=shape, mode='nearest')[:, 0] > .5
            if not mms[key].flatten(1).any(1).all():
                raise ValueError(f'No valid supervision at {key}')
        return dict(imgs=list(image_tensor.unbind(1)), proj_matrices=pms, depth=dms,
                    mask=mms, depth_values=torch.from_numpy(np.stack(ranges)).to(device))


def boundary(valid):
    masks = valid.detach().cpu().numpy().astype(np.uint8)
    bands = [(cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 5) & (mask > 0)
             for mask in masks]
    return torch.from_numpy(np.stack(bands)).to(valid.device)


def load_model(args):
    if sha(args.checkpoint) != INITIAL_SHA:
        raise ValueError('Initial checkpoint must be the verified official CasDiffMVS MVG weight')
    sys.path.insert(0, str(args.upstream))
    from models.diffusion import CasDiffMVS
    model = CasDiffMVS(model_options(), test=False).cuda()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['model']
    model.load_state_dict(state, strict=True)
    return model


def train_mode(model, feature_trainable):
    model.train()
    model.test = False
    model.feature.requires_grad_(feature_trainable)
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def loss_for(model, sample, variant):
    from models.loss import compute_inverse_loss
    from models.module import depth_to_disp
    output = model(sample['imgs'], sample['proj_matrices'], sample['depth_values'], sample['depth'])
    loss, parts = compute_inverse_loss(model_options(), output['depth'], output['conf'],
        sample['depth'], sample['mask'], sample['depth_values'], loss_rate=.9, iters=[1, 3, 3])
    if variant == 'B':
        valid = sample['mask']['stage4']
        band = boundary(valid)
        bounds = sample['depth_values']
        near = 1 / bounds[:, -1, None, None]
        far = 1 / bounds[:, 0, None, None]
        truth = torch.where(valid, sample['depth']['stage4'], far)
        error = (depth_to_disp(output['depth'][-1], near, far) - depth_to_disp(truth, near, far)).abs()
        weights = 1 + band.float()
        # Replace only the final-stage plain L1 with normalized contour-weighted L1.
        loss = loss + (error[valid] * weights[valid]).sum() / weights[valid].sum() - error[valid].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite training loss')
    return loss, float(parts[f'l{len(output["depth"])-1}'].detach())


@torch.inference_mode()
def evaluate(model, data, keys, label):
    model.eval()
    model.test = True
    sums = {}
    begin = time.monotonic()
    with torch.random.fork_rng(devices=[0]):
        for index, key in enumerate(keys):
            scan, name = key
            sample = data.batch([key])
            torch.manual_seed(123 + int(scan) * 100 + int(Path(name).stem.split('_')[-1]))
            pred = model(sample['imgs'], sample['proj_matrices'], sample['depth_values'])['depth'][-1]
            valid = sample['mask']['stage4']
            if not (torch.isfinite(pred[valid]) & (pred[valid] > 0)).all():
                raise FloatingPointError(f'Invalid evaluation depth: {key}')
            truth = sample['depth']['stage4']
            residual = (pred - truth).abs() / truth.clamp_min(1e-8)
            band = boundary(valid)
            inner = valid & ~band
            row = np.array([valid.sum().item(), band.sum().item(), inner.sum().item(),
                residual[valid].sum(dtype=torch.float64).item(), residual[band].sum(dtype=torch.float64).item(),
                residual[inner].sum(dtype=torch.float64).item(), ((residual <= .01) & valid).sum().item()], dtype=np.float64)
            sums[scan] = sums.get(scan, np.zeros(7, dtype=np.float64)) + row
            if (index + 1) % 144 == 0:
                print(f'{label} evaluation {index+1}/{len(keys)}', flush=True)
    def metric(row):
        return dict(absrel=float(row[3] / row[0]), contour_absrel=float(row[4] / max(row[1], 1)),
                    interior_absrel=float(row[5] / max(row[2], 1)), within_1pct=float(row[6] / row[0]), valid_fraction=1.)
    by_scan = {scan: metric(row) for scan, row in sums.items()}
    macro = {key: float(np.mean([row[key] for row in by_scan.values()])) for key in next(iter(by_scan.values()))}
    return dict(overall=macro, pixel_weighted=metric(sum(sums.values())), by_scan=by_scan,
                reference_views=len(keys), seconds=time.monotonic() - begin)


def schedule(data, epoch):
    rng = np.random.default_rng([SEED, epoch])
    scans = sorted(data.bounds)
    orders = {scan: rng.permutation(36).tolist() for scan in scans}
    return [(str(scan), f'view_{orders[str(scan)][visit]:03d}.png')
            for visit in range(36) for scan in rng.permutation(scans)]


def quick_keys(validation):
    scans = sorted(validation.bounds, key=lambda scan: hashlib.sha256(f'validation-monitor:{SEED}:{scan}'.encode()).hexdigest())
    y = [scan for scan in scans if int(scan) < 526][:9]
    z = [scan for scan in scans if int(scan) >= 526][:3]
    return [(scan, f'view_{ring * 12 + int(hashlib.sha256(scan.encode()).hexdigest()[:4], 16) % 12:03d}.png')
            for scan in y + z for ring in range(3)]


def qualified(metrics, baseline):
    m, b = metrics['overall'], baseline['overall']
    return (m['interior_absrel'] <= 1.02 * b['interior_absrel']
            and m['absrel'] <= 1.02 * b['absrel'] and m['contour_absrel'] < b['contour_absrel'])


def run_training(args, model, training, validation, monitor, baseline, variant, updates, phase):
    output = args.output / phase
    output.mkdir(exist_ok=True)
    rest = [p for name, p in model.named_parameters() if not name.startswith('feature.')]
    optimizer = torch.optim.AdamW([dict(params=list(model.feature.parameters()), lr=0.),
                                   dict(params=rest, lr=1e-5)], weight_decay=1e-4)
    progress = output / 'last.pt'
    start, best, stale, history = 0, float('inf'), 0, []
    full = phase == 'full'
    if progress.is_file():
        state = torch.load(progress, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        start, best, stale, history = state['update'], state['best'], state['stale'], state['history']
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    per_epoch = math.ceil(len(training.items) / 8)
    epoch_orders = {}
    started = time.monotonic()
    for update in range(start, updates):
        if full:
            epoch, step = divmod(update, per_epoch)
            epoch_orders.setdefault(epoch, schedule(training, epoch + 1))
            keys = epoch_orders[epoch][step*8:(step+1)*8]
            decay = .1 + .9 * .5 * (1 + math.cos(math.pi * min(1., update / max(updates-1, 1))))
            warm = min(1., (update + 1) / 100)
            optimizer.param_groups[0]['lr'] = 2e-6 * decay * warm
            optimizer.param_groups[1]['lr'] = 1e-5 * decay * warm
        else:
            epoch_orders.setdefault(0, schedule(training, 0))
            keys = epoch_orders[0][update*8:(update+1)*8]
        train_mode(model, full)
        optimizer.zero_grad(set_to_none=True)
        loss_sum, depth_sum = 0., 0.
        begin = time.monotonic()
        for offset in range(0, len(keys), args.batch_size):
            micro = keys[offset:offset+args.batch_size]
            sample = training.batch(micro)
            loss, depth_loss = loss_for(model, sample, variant)
            factor = len(micro) / len(keys)
            (loss * factor).backward()
            loss_sum += loss.item() * factor
            depth_sum += depth_loss * factor
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        done = update + 1
        if done % 5 == 0 or done == 1:
            status = dict(phase=phase,variant=variant,update=done,total_updates=updates,
                loss=loss_sum,final_inverse_l1=depth_sum,gradient_norm=float(grad),
                seconds_per_update=time.monotonic()-begin,elapsed_seconds=time.monotonic()-started,
                gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                learning_rates=[group['lr'] for group in optimizer.param_groups])
            json_save(args.output/'status.json',status)
            print(json.dumps(status),flush=True)
        check = done % (250 if full else 50) == 0 or done == updates
        if check:
            metrics = evaluate(model, validation, validation.items if full else monitor, phase)
            history.append(dict(update=done,metrics=metrics))
            acceptable = qualified(metrics, baseline)
            score = metrics['overall']['contour_absrel'] if acceptable else float('inf')
            if score < best:
                best, stale = score, 0
                save_checkpoint(output/'best.ckpt',dict(model=model.state_dict(),update=done,metrics=metrics,
                    variant=variant,phase=phase,source_checkpoint_sha256=INITIAL_SHA))
            else:
                stale += 1
            json_save(output/'history.json',history)
            print(f'{phase} validation {done}: {metrics["overall"]}, acceptable={acceptable}',flush=True)
        if done % (50 if full else 25) == 0 or check:
            save_checkpoint(progress,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                update=done,best=best,stale=stale,history=history,cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),variant=variant,phase=phase))
        if full and check and stale >= 4:
            print('Full-stage early stop after four full-validation checks without improvement',flush=True)
            break
    best_path=output/'best.ckpt'
    if best_path.is_file():
        state=torch.load(best_path,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model'],strict=True)
        return best_path
    return None


def probe(args, groups):
    scans = groups['train'][:2]
    data = Captures(args.captures, scans, args.capture_receipt)
    results = []
    selected = None
    for batch_size in (2, 1):
        seed_all()
        model = load_model(args)
        train_mode(model, True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
        torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        try:
            for step in range(2):
                keys = [(scans[index % len(scans)], f'view_{step*12:03d}.png') for index in range(batch_size)]
                optimizer.zero_grad(set_to_none=True)
                loss, _ = loss_for(model, data.batch(keys), 'B')
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
            peak = torch.cuda.max_memory_reserved()
            safe = peak < .85 * torch.cuda.get_device_properties(0).total_memory
            results.append(dict(batch_size=batch_size,peak_reserved_mib=peak/2**20,
                seconds=time.monotonic()-begin,loss=float(loss),gradient_norm=float(grad),safe=safe))
            if safe:
                selected=batch_size
        except torch.OutOfMemoryError:
            results.append(dict(batch_size=batch_size,oom=True))
        finally:
            del model,optimizer
            if 'loss' in locals(): del loss
            torch.cuda.empty_cache()
        if selected:
            break
    if selected is None:
        raise RuntimeError('Native 1K FP32 backward does not fit safely at batch1')
    # Probe updates are discarded; formal runs reload official weights.
    json_save(args.output/'probe.json',dict(batch_size=selected,effective_batch=8,results=results,
        precision='FP32',width_height=list(SIZE),probe_weights_discarded=True))
    print('Native1K probe passed: '+json.dumps(results),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures',type=Path,required=True)
    parser.add_argument('--splits',type=Path,required=True)
    parser.add_argument('--capture-receipt',type=Path,required=True)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    seed_all()
    groups=splits(args.splits)
    if args.probe:
        probe(args,groups)
        return
    args.batch_size=json.loads((args.output/'probe.json').read_text())['batch_size']
    training=Captures(args.captures,groups['train'],args.capture_receipt)
    validation=Captures(args.captures,groups['validation'],args.capture_receipt)
    monitor=quick_keys(validation)
    manifest=dict(seed=SEED,splits=groups,split_sha256=SPLIT_SHA,source_checkpoint_sha256=INITIAL_SHA,
        trainer_sha256=sha(__file__),options=vars(model_options()),width_height=list(SIZE),
        batch_size=args.batch_size,effective_batch=8,precision='FP32 with TF32',optimizer='AdamW',
        weight_decay=1e-4,gradient_clip=2.,monitor=monitor,pilot_updates_each=200,
        full_epochs=2,full_updates=2*math.ceil(len(training.items)/8),
        training_capture_hashes=training.hashes,validation_capture_hashes=validation.hashes,
        test_assets_loaded=False,pointr_outputs_used=False,
        forbidden_scan_ids='0553 and above',gpu=torch.cuda.get_device_name())
    existing=args.output/'manifest.json'
    if existing.exists() and json.loads(existing.read_text())!=json.loads(json.dumps(manifest)):
        raise ValueError('Refusing to resume under a different training manifest')
    json_save(existing,manifest)
    model=load_model(args)
    baseline_path=args.output/'baseline.json'
    if not baseline_path.exists():
        quick=evaluate(model,validation,monitor,'baseline_monitor')
        full=evaluate(model,validation,validation.items,'baseline_full')
        json_save(baseline_path,dict(quick=quick,full=full))
    baseline=json.loads(baseline_path.read_text())
    candidates={}
    for variant in ('A','B'):
        seed_all()
        original=torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model']
        model.load_state_dict(original,strict=True)
        del original
        best=run_training(args,model,training,validation,monitor,baseline['quick'],variant,200,'pilot_'+variant)
        if best:
            metrics=evaluate(model,validation,validation.items,'pilot_'+variant+'_full')
            json_save(args.output/('pilot_'+variant)/'full_validation.json',metrics)
            if qualified(metrics,baseline['full']):
                candidates[variant]=dict(path=str(best),metrics=metrics)
    if not candidates:
        json_save(args.output/'result.json',dict(status='no_pilot_improvement',selected='official',
            reason='Neither pilot passed full-validation contour and interior/overall quality guards',test_evaluated=False))
        return
    selected=min(candidates,key=lambda name:candidates[name]['metrics']['overall']['contour_absrel'])
    json_save(args.output/'pilot_selection.json',dict(selected=selected,candidates=candidates))
    model.load_state_dict(torch.load(candidates[selected]['path'],map_location='cpu',weights_only=False)['model'],strict=True)
    seed_all()
    best=run_training(args,model,training,validation,monitor,baseline['full'],selected,
        manifest['full_updates'],'full')
    # Keep the qualified pilot if expanded training does not improve on it.
    chosen=candidates[selected]['path']
    chosen_metrics=candidates[selected]['metrics']
    if best:
        state=torch.load(best,map_location='cpu',weights_only=False)
        if state['metrics']['overall']['contour_absrel']<chosen_metrics['overall']['contour_absrel']:
            chosen,chosen_metrics=str(best),state['metrics']
    state=torch.load(chosen,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'],strict=True)
    final=evaluate(model,validation,validation.items,'final_validation')
    target=args.output/'casdiffmvs_thuman_1k_best.ckpt'
    save_checkpoint(target,dict(model=model.state_dict(),training_metadata=manifest,validation=final,
        selected_from=chosen,source_checkpoint_sha256=INITIAL_SHA))
    # Verify the exported inference state strictly, without opening test captures.
    model.load_state_dict(torch.load(target,map_location='cpu',weights_only=True)['model'],strict=True)
    json_save(args.output/'result.json',dict(status='completed',checkpoint=str(target),sha256=sha(target),
        variant=selected,validation=final,baseline=baseline['full'],test_evaluated=False))


if __name__=='__main__':
    try:
        main()
    except Exception:
        print(traceback.format_exc(),flush=True)
        raise
