"""Fine-tune the Hero depth decoder on calibrated THuman renders."""

import argparse
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hero import COMMIT, ASSETS, configure_checkpoint_options, extract_archive


ROOT = Path(__file__).resolve().parents[2]
HELD_OUT = ('0000', '0013', '0018')
MEAN = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
STD = torch.tensor((0.229, 0.224, 0.225))[:, None, None]


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def write_json(value, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_model(settings, output):
    for key in ('source_archive', 'checkpoint', 'dino_source_archive'):
        if key == 'dino_source_archive' and not settings.get(key):
            continue
        expected = settings.get('checkpoint_sha256', ASSETS[key]) if key == 'checkpoint' else ASSETS[key]
        with Path(settings[key]).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected SHA-256 for Hero {key}')
    source = output / 'upstream'
    with ZipFile(settings['source_archive']) as archive:
        prefix = f'mvsanywhere-{COMMIT}/src/'
        for name in archive.namelist():
            if name.startswith(prefix) and name.endswith('.py'):
                destination = source / 'src' / name[len(prefix):]
                if not destination.resolve().is_relative_to(source.resolve()):
                    raise ValueError(f'Invalid upstream source path {name}')
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(name))
    sys.path[:0] = [str(source / 'src'), *settings['python_paths']]
    from mvsanywhere.experiment_modules import sr_depth_model

    hub = Path(settings['hub'])
    torch.hub.set_dir(str(hub))
    dino_source = hub / 'facebookresearch_dinov2_main'
    if settings.get('dino_source_archive'):
        extract_archive(settings['dino_source_archive'], dino_source)
    original_load = torch.hub.load

    def load_local_dino(repo, name, *args, **kwargs):
        if repo != 'facebookresearch/dinov2':
            raise ValueError(f'Unexpected Torch Hub repository {repo}')
        return original_load(str(dino_source), name, *args, source='local', pretrained=False, **kwargs)

    base = torch.load(settings['checkpoint'], map_location='cpu', weights_only=False, mmap=True)
    options = configure_checkpoint_options(base)
    # The full checkpoint already includes both encoder state dictionaries.
    matching_encoder = partial(sr_depth_model.ResnetMatchingEncoder, pretrained=False)
    with patch.object(torch.hub, 'load', load_local_dino), \
            patch.object(sr_depth_model, 'ResnetMatchingEncoder', matching_encoder):
        model = sr_depth_model.DepthModel(options)
    model.load_state_dict(base['state_dict'], strict=True)
    model.depth_decoder.set_prediction_scale(1.0)
    model.requires_grad_(False)
    model.depth_decoder.requires_grad_(True)
    model.depth_decoder.sky_convs.requires_grad_(False)
    return model.cuda().eval(), options, base['state_dict']


class Captures:
    def __init__(self, root, scan_ids, size, matching_scale):
        self.root = root
        self.size = size
        self.views = {}
        self.sources = {}
        self.depth_paths = {}
        self.items = []
        for scan in scan_ids:
            folder = root / scan
            capture = json.loads((folder / 'capture.json').read_text(encoding='utf-8'))
            if capture['sample'] != scan or capture['raster_pixel_center'] != 0.5:
                raise ValueError(f'Unexpected capture geometry for {scan}')
            names = {camera['name'] for camera in capture['cameras']}
            if names != set(capture['sources']):
                raise ValueError(f'Incomplete source list for {scan}')
            for camera in capture['cameras']:
                name = camera['name']
                group = capture['sources'][name]
                if len(group) != 4 or len(set(group)) != 4 or not set(group) <= names - {name}:
                    raise ValueError(f'Invalid sources for {scan}/{name}')
                target = folder / 'gt_depth' / f'{name}.npy'
                if not target.is_file():
                    target = target.with_suffix('.npy.z')
                for file in (folder / 'images' / name, target):
                    if not file.is_file():
                        raise FileNotFoundError(file)
                key = (scan, name)
                self.depth_paths[key] = target
                K = torch.eye(4)
                scale = torch.tensor([size[0] / camera['WH'][0], size[1] / camera['WH'][1], 1.0])
                K[:3, :3] = torch.tensor(camera['K']) * scale[:, None]
                matching_K = K.clone()
                matching_K[:2] *= matching_scale
                pose = torch.eye(4)
                pose[:3] = torch.tensor(camera['cam_from_world'])
                self.views[key] = {
                    'K_matching_b44': matching_K,
                    'invK_matching_b44': torch.linalg.inv(matching_K),
                    'invK_s0_b44': torch.linalg.inv(K),
                    'cam_T_world_b44': pose,
                    'world_T_cam_b44': torch.linalg.inv(pose),
                }
                self.sources[key] = [(scan, source) for source in group]
                self.items.append(key)

    def image(self, key):
        scan, name = key
        with Image.open(self.root / scan / 'images' / name) as image:
            rgb = np.array(image.convert('RGB').resize(self.size, Image.Resampling.BILINEAR))
        return {**self.views[key], 'image_b3hw': (torch.from_numpy(rgb).permute(2, 0, 1) / 255 - MEAN) / STD}

    def depth(self, key):
        path = self.depth_paths[key]
        if path.suffix == '.z':
            array = np.load(io.BytesIO(zlib.decompress(path.read_bytes())), allow_pickle=False)
        else:
            array = np.load(path, allow_pickle=False)
        depth = torch.from_numpy(array)[None, None]
        if depth.shape[-2:] != self.size[::-1]:
            depth = F.interpolate(depth, size=self.size[::-1], mode='nearest-exact')
        return depth[0]

    def batch(self, keys):
        current_views = [self.image(key) for key in keys]
        source_groups = [[self.image(source) for source in self.sources[key]] for key in keys]
        current = {name: torch.stack([view[name] for view in current_views]).cuda() for name in current_views[0]}
        source_batch = {name: torch.stack([torch.stack([view[name] for view in sources]) for sources in source_groups]).cuda()
                        for name in current_views[0]}
        depth = torch.stack([self.depth(key) for key in keys]).cuda()
        valid = torch.isfinite(depth) & (depth > 0)
        if not valid.flatten(1).any(dim=1).all().item():
            raise ValueError(f'Missing valid depth in batch {keys}')
        return current, source_batch, depth, valid


def depth_loss(outputs, depth, valid, current, normals, pixel_weights=None):
    log_true = torch.where(valid, depth, 1.0).log()
    losses = []
    for level in range(4):
        pred = outputs[f'log_depth_pred_s{level}_b1hw']
        pred = F.interpolate(pred, size=depth.shape[-2:], mode='nearest')
        error = (pred[valid] - log_true[valid]).abs()
        if pixel_weights is None:
            losses.append(error.mean() / 2**level)
        else:
            weights = pixel_weights[valid]
            losses.append((error * weights).sum() / weights.sum() / 2**level)

    residual = outputs['log_depth_pred_s0_b1hw'] - log_true
    gradient = 0.0
    for stride in (1, 2, 4):
        error = residual[:, :, ::stride, ::stride]
        mask = valid[:, :, ::stride, ::stride]
        for differences, valid_neighbors in ((error, mask), (error.transpose(-2, -1), mask.transpose(-2, -1))):
            pairs = valid_neighbors[..., 1:] & valid_neighbors[..., :-1]
            delta = differences.diff(dim=-1).abs()
            gradient = gradient + delta.masked_select(pairs).sum() / pairs.sum().clamp_min(1)

    # Five-pixel smoothing and the normal stencil need a valid seven-pixel neighborhood.
    invalid = F.pad((~valid).float(), (3, 3, 3, 3), value=1.0)
    normal_valid = F.max_pool2d(invalid, kernel_size=7, stride=1) == 0
    target_normals = normals(torch.where(valid, depth, 0.0), current['invK_s0_b44'])
    pred_normals = normals(outputs['depth_pred_s0_b1hw'], current['invK_s0_b44'])
    cosine_error = 1 - (target_normals * pred_normals).sum(1, keepdim=True).clamp(-1.0, 1.0)
    normal = cosine_error.masked_select(normal_valid).sum() / normal_valid.sum().clamp_min(1)
    return sum(losses) + gradient / 6 + 0.1 * normal


@torch.inference_mode()
def evaluate(model, captures):
    stats = {scan: torch.zeros(5, device='cuda', dtype=torch.float64) for scan, _ in captures.items}
    for key in captures.items:
        current, sources, depth, valid = captures.batch([key])
        outputs = model('test', current, sources, unbatched_matching_encoder_forward=True,
                        num_refinement_steps=1)
        gt = depth[valid]
        prediction = outputs['depth_pred_s0_b1hw'][valid]
        available = torch.isfinite(prediction) & (prediction > 0)
        error = (prediction[available] - gt[available]).abs()
        relative = error / gt[available]
        values = torch.stack((valid.sum(), available.sum(), relative.sum(dtype=torch.float64),
                              error.sum(dtype=torch.float64), (relative <= 0.01).sum()))
        stats[key[0]] += values

    def aggregate(values):
        pixels, predicted, relative, absolute, accurate = values.tolist()
        if not predicted:
            raise RuntimeError('No valid predicted depth on evaluation data')
        return dict(ground_truth_pixels=int(pixels), valid_fraction=predicted / pixels,
                    abs_rel=relative / predicted, mae_body_heights=absolute / predicted,
                    within_1pct=accurate / pixels)

    return {'overall': aggregate(sum(stats.values())),
            'by_scan': {scan: aggregate(values) for scan, values in stats.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'core_pipeline/config.hero.windows.local.json')
    parser.add_argument('--scan-list', type=Path, help='JSON list of eligible scan IDs')
    parser.add_argument('--held-out-captures', type=Path, default=ROOT / 'outputs/depth_benchmark/384x288/inputs')
    parser.add_argument('--checkpoint-name', default='mvsanywhere_hero_thuman_first.ckpt')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--reference-stride', type=int, default=1)
    parser.add_argument('--width', type=int, default=192)
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    size = (args.width, args.height)
    if any(value < 32 or value % 16 for value in size):
        parser.error('Both dimensions must be at least 32 and divisible by 16')
    if args.batch_size < 1 or args.reference_stride < 1:
        parser.error('Batch size and reference stride must be positive')
    if Path(args.checkpoint_name).name != args.checkpoint_name or not args.checkpoint_name.endswith('.ckpt'):
        parser.error('Checkpoint name must be a .ckpt filename without directories')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = json.loads(args.config.read_text(encoding='utf-8'))['mvs']['hero']
    seed, accumulation, learning_rate = 20261126, 4, 1e-5
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, options, base_state = load_model(settings, output)
    from mvsanywhere.utils.geometry_utils import NormalGenerator

    capture_root = output / 'captures'
    if args.scan_list:
        train_ids = json.loads(args.scan_list.read_text(encoding='utf-8'))
        if (not isinstance(train_ids, list) or any(not isinstance(scan, str) or not scan.isascii() or not scan.isdigit() for scan in train_ids)
                or set(HELD_OUT).intersection(train_ids) or len(set(train_ids)) != len(train_ids)):
            raise ValueError('Scan list must contain unique numeric training IDs and exclude held-out scans')
        train_ids = sorted(train_ids)
    else:
        train_ids = sorted(path.name for path in (ROOT / 'data/thuman21_model').iterdir()
                           if path.is_dir() and path.name not in HELD_OUT)
    if args.probe:
        train_ids = [scan for scan in train_ids if (capture_root / scan / 'capture.json').is_file()][:1]
    train = Captures(capture_root, train_ids, size, options.matching_scale)
    eligible = [item for item, (scan, name) in enumerate(train.items)
                if (int(Path(name).stem.split('_')[-1]) - int(scan)) % args.reference_stride == 0]
    order = np.random.default_rng(seed).permutation(eligible)
    if args.probe:
        order = order[:accumulation * args.batch_size]
    if not len(order):
        raise ValueError('No training samples are available')

    metadata = dict(source_commit=COMMIT, source_checkpoint_sha256=settings.get('checkpoint_sha256', ASSETS['checkpoint']), training_scans=train_ids,
                    held_out_scans=list(HELD_OUT), image_size=list(size), reference_views=len(order),
                    source_views=4, depth_units='body_heights', epochs=1, seed=seed, accumulation=accumulation,
                    learning_rate=learning_rate, optimizer='AdamW', trainable='DPT depth decoder excluding sky heads',
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    depth_loss='multiscale log L1 + mean gradient L1 + 0.1 * normal cosine error',
                    gpu=torch.cuda.get_device_name(), precision='float32 with TF32 enabled')
    if args.batch_size != 1 or args.reference_stride != 1:
        metadata.update(batch_size=args.batch_size, reference_stride=args.reference_stride)
    checkpoint_path = output / 'last.training.pt'
    held_out = None
    if not args.probe:
        manifest_path = output / 'manifest.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != metadata:
            raise RuntimeError('This output directory already has a different training configuration')
        write_json(metadata, manifest_path)
        held_out = Captures(args.held_out_captures, HELD_OUT, size, options.matching_scale)
        baseline_path = output / 'baseline.json'
        if not baseline_path.exists():
            print(f'Initial Hero baseline on {len(held_out.items)} held-out tuples', flush=True)
            write_json(evaluate(model, held_out), baseline_path)

    torch.manual_seed(seed)
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=learning_rate, weight_decay=1e-4)
    norms = NormalGenerator(size[1], size[0]).cuda()
    optimizer.zero_grad(set_to_none=True)
    start_at, loss_sum, updates = 0, 0.0, 0
    if not args.probe and checkpoint_path.exists():
        resume = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if resume['trainable'].keys() != trainable.keys():
            raise RuntimeError('Resume checkpoint has a different trainable parameter set')
        model.load_state_dict(resume['trainable'], strict=False)
        optimizer.load_state_dict(resume['optimizer'])
        torch.set_rng_state(resume['cpu_rng'])
        start_at, loss_sum, updates = resume['examples'], resume['loss_sum'], resume['updates']
        del resume

    start_time = time.monotonic()
    print(f'Train from {start_at}/{len(order)}, {len(train_ids)} scans, {metadata["trainable_parameters"]:,} trainable parameters', flush=True)
    torch.cuda.reset_peak_memory_stats()
    batch_size = args.batch_size
    update_size = accumulation * batch_size
    for position in range(start_at, len(order), batch_size):
        keys = [train.items[index] for index in order[position:position + batch_size]]
        current, sources, depth, valid = train.batch(keys)
        near = torch.where(valid, depth, torch.inf).flatten(1).amin(dim=1)
        far = torch.where(valid, depth, -torch.inf).flatten(1).amax(dim=1)
        current['min_depth'] = near * (0.5 + 0.5 * torch.rand(len(keys)).cuda())
        current['max_depth'] = far * (1.0 + torch.rand(len(keys)).cuda())
        prediction = model('train', current, sources, estimate_depth_range=False)
        loss = depth_loss(prediction, depth, valid, current, norms)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f'Non-finite loss in batch {keys}, beginning at tuple {position + 1}')
        loss_sum += loss.item() * len(keys)
        group_size = min(update_size, len(order) - position // update_size * update_size)
        (loss * (len(keys) / group_size)).backward()
        done = position + len(keys)
        if done % update_size == 0 or done == len(order):
            torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
        if done % 12 == 0 or done == len(order):
            peak = torch.cuda.max_memory_reserved() / 2**20
            elapsed = time.monotonic() - start_time
            print(f'{done}/{len(order)} | loss {loss_sum / done:.5f} | GPU reserved {peak:.0f} MiB | {elapsed:.1f}s', flush=True)
        if not args.probe and (done % (18 * update_size) == 0 or done == len(order)):
            atomic_save(dict(examples=done, loss_sum=loss_sum, updates=updates, optimizer=optimizer.state_dict(),
                             cpu_rng=torch.get_rng_state(), trainable={name: p.detach().cpu() for name, p in trainable.items()}),
                        checkpoint_path)

    if args.probe:
        return
    final_path = output / args.checkpoint_name
    # The official model rebuilds projection buffers for each input size. Preserve
    # their checkpoint values and export only the learned decoder changes.
    base_state.update({name: value.detach().cpu() for name, value in trainable.items()})
    atomic_save(dict(state_dict=base_state, hyper_parameters={'opts': options, 'args': None},
                     training_metadata=metadata), final_path)
    del model, optimizer, trainable, base_state
    model, _, _ = load_model(settings, output)
    verified = torch.load(final_path, map_location='cpu', weights_only=False, mmap=True)
    model.load_state_dict(verified['state_dict'], strict=True)
    del verified
    print(f'Final Hero checkpoint verified, evaluating {len(held_out.items)} held-out tuples', flush=True)
    result = dict(training_loss_mean=loss_sum / len(order), training_examples=len(order), optimizer_updates=updates,
                  baseline=json.loads((output / 'baseline.json').read_text(encoding='utf-8')),
                  fine_tuned=evaluate(model, held_out))
    write_json(result, output / 'result.json')
    print(json.dumps({name: result[name]['overall'] for name in ('baseline', 'fine_tuned')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
