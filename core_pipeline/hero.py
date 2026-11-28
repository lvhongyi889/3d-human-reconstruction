"""Run MVSAnywhere Hero on an undistorted COLMAP workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from unittest.mock import patch
from zipfile import ZipFile

COMMIT = '5bd49bba0992aa56060e1aa3bb40b2150b04726f'
ASSETS = {
    # Official codeload archive at COMMIT; GitHub archive bytes differ from the 2026-11-20 snapshot.
    'source_archive': '3ec34fbf0e1ae34a1d48cc705073615ef49b3e2ff22f75a8ffd46dac638e8d5f',
    'checkpoint': '00878bab903b1d384cd6bb9ea092e247a9036d429cb8bcc3d6dcbb81f67e556d',
    'dinov2_vitb14_pretrain.pth': '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73',
    'resnet18_lpf4_finetune-8cc58f59.pth': '8cc58f59a3015f2a102d5c06dcdcfc7699af6df198fae8ea8bc2a2226a699ec7',
    'dino_source_archive': '5aad62793ea99f187f1b7377d7bf388ae5e517fe00949705e5e4b72223f62d56',
}
SUFFIX = 'geometric'  # COLMAP stereo-fusion filename convention for the staged maps.


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def depth_range_settings(settings):
    mode = settings.get('depth_range_mode', 'auto')
    steps = settings.get('refinement_steps', 1)
    require(mode in ('auto', 'silhouette_hull'), 'Hero 深度范围模式必须是 auto 或 silhouette_hull。')
    require(type(steps) is int and steps in (0, 1), 'Hero 自动深度范围细化次数必须是 0 或 1。')
    return mode, steps


def asset_files(settings):
    hub = Path(settings['hub'])
    files = {
        'source_archive': Path(settings['source_archive']),
        'checkpoint': Path(settings['checkpoint']),
        **{name: hub / 'checkpoints' / name for name in ASSETS if name.endswith('.pth')},
    }
    if settings.get('dino_source_archive'):
        files['dino_source_archive'] = Path(settings['dino_source_archive'])
    return files


def check_assets(settings, verify_hashes=False):
    for key in ('hub', 'source_archive', 'checkpoint'):
        require(settings.get(key), f'请配置 mvs.hero.{key}')
    checkpoint_hash = settings.get('checkpoint_sha256', ASSETS['checkpoint'])
    require(isinstance(checkpoint_hash, str) and re.fullmatch(r'[0-9a-fA-F]{64}', checkpoint_hash),
            'mvs.hero.checkpoint_sha256 必须是 64 位十六进制 SHA-256。')
    expected = {**ASSETS, 'checkpoint': checkpoint_hash.lower()}
    for name, path in asset_files(settings).items():
        require(path.is_file(), f'缺少 Hero 运行文件：{path}')
        if verify_hashes:
            with path.open('rb') as stream:
                require(hashlib.file_digest(stream, 'sha256').hexdigest() == expected[name],
                        f'Hero 文件 SHA-256 不符：{path}')
    dino_source = Path(settings['hub']) / 'facebookresearch_dinov2_main'
    require((dino_source / 'hubconf.py').is_file() or
            bool(settings.get('dino_source_archive') and Path(settings['dino_source_archive']).is_file()),
            'Hero 缺少已准备的 DINOv2 源码缓存。')
    for folder in settings['python_paths']:
        require(Path(folder).is_dir(), f'Hero Python 依赖目录不存在：{folder}')
    for key in ('python', 'ffmpeg'):
        if settings.get(key):
            require(Path(settings[key]).is_file(), f'Hero {key} 路径不存在：{settings[key]}')
    return expected


def configure_checkpoint_options(checkpoint):
    options = checkpoint['hyper_parameters']['opts']
    options.da_weights_path = None  # The checkpoint includes the full model state.
    grid = checkpoint['state_dict']['compute_normals.backproject.pix_coords_13N']
    saved_width, saved_height = (int(grid[0, axis, -1] + 0.5) for axis in (0, 1))
    configured_size = (int(options.image_width * options.prediction_scale),
                       int(options.image_height * options.prediction_scale))
    if configured_size != (saved_width, saved_height):
        # Fine-tuning exports can store the inference scale with the original training buffers.
        options.prediction_scale = max(saved_width / options.image_width, saved_height / options.image_height)
    return options


def extract_archive(archive, target):
    """Populate a Torch Hub source folder from a GitHub archive with one root folder."""
    target = Path(target)
    if (target / 'hubconf.py').is_file():
        return
    require(bool(archive) and Path(archive).is_file(), f'缺少源码包：{archive}')
    with ZipFile(archive) as source:
        names = source.namelist()
        root = names[0].split('/')[0] + '/'
        for name in names:
            if name.startswith(root) and not name.endswith('/'):
                rel = Path(name[len(root):])
                require(not rel.is_absolute() and '..' not in rel.parts, f'源码包含不安全路径：{name}')
                path = target / rel
                require(path.resolve().is_relative_to(target.resolve()), f'源码包路径越界：{name}')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source.read(name))
    require((target / 'hubconf.py').is_file(), f'源码包缺少 hubconf.py：{archive}')


def image_size(cameras, longest):
    import numpy as np

    # One model grid serves all views. Scale each camera independently to that grid.
    aspect = float(np.median([c['WH'][0] / c['WH'][1] for c in cameras]))
    size = (longest, longest / aspect) if aspect >= 1 else (longest * aspect, longest)
    return tuple(max(32, round(dimension / 16) * 16) for dimension in size)


def select_sources(cameras, images, fixed):
    import numpy as np

    names = {c['name'] for c in cameras}
    require(len(names) >= 5, 'Hero 需要至少 5 张注册视图（1 张参考图和 4 张源图）。')
    if fixed is not None:
        require(isinstance(fixed, dict) and names == set(fixed), '固定源图表必须恰好覆盖全部参考图。')
        for name, source in fixed.items():
            require(isinstance(source, list) and len(source) == len(set(source)) == 4
                    and set(source) <= names - {name}, f'无效 Hero 固定源图：{name}')
        return fixed

    tracks = {c['name']: {int(point) for point in images[c['image_id']].point3D_ids if point > 0} for c in cameras}
    centers = {}
    for c in cameras:
        pose = np.asarray(c['cam_from_world'])
        centers[c['name']] = -pose[:, :3].T @ pose[:, 3]
    sources = {}
    for name in tracks:
        ranked = []
        for other, observations in tracks.items():
            baseline = float(np.linalg.norm(centers[name] - centers[other]))
            if baseline <= 1e-9:
                continue
            shared = len(tracks[name] & observations)
            if shared:
                ranked.append((-shared, baseline, other))
        require(len(ranked) >= 4, f'Hero 参考图 {name} 的非重合共视相机少于 4 个。')
        sources[name] = [other for _, _, other in sorted(ranked)[:4]]
    return sources


def write_map(path, array):
    height, width = array.shape[:2]
    channels = 1 if array.ndim == 2 else array.shape[2]
    # COLMAP stores one row-major plane per channel after the ASCII header.
    with path.open('xb') as stream:
        stream.write(f'{width}&{height}&{channels}&'.encode('ascii'))
        array.reshape(height, width, channels).transpose(2, 0, 1).astype('<f4').tofile(stream)


def infer(job):
    from hero_depth_range import predict_with_depth_range, silhouette_hull_depth_ranges

    settings = job['settings']
    range_mode, refinement_steps = depth_range_settings(settings)
    asset_hashes = check_assets(settings, verify_hashes=True)
    os.environ.setdefault('PWD', str(Path.cwd()))  # Upstream tuple loader reads PWD on all platforms.
    gpu = settings.get('gpu')
    if gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    if settings.get('ffmpeg'):
        os.environ['IMAGEIO_FFMPEG_EXE'] = settings['ffmpeg']
    workspace = Path(job['workspace'])
    masks = Path(job['masks'])
    results = Path(job['results'])
    results.mkdir()
    cameras = job['cameras']
    depth_ranges = silhouette_hull_depth_ranges(cameras, masks) if range_mode == 'silhouette_hull' else {}
    by_id = {str(c['image_id']): c for c in cameras}
    by_name = {c['name']: c for c in cameras}
    with tempfile.TemporaryDirectory(prefix='hero-source-') as temp:
        staging = Path(temp)
        source_root = staging / 'official'
        with ZipFile(settings['source_archive']) as archive:
            archive.extractall(source_root)
        repo_root = next((p for p in source_root.iterdir() if (p / 'src').is_dir()), source_root)
        sys.path[:0] = [str(repo_root / 'src'), *settings['python_paths']]
        import numpy as np
        from PIL import Image
        import torch
        from torch.utils.data import DataLoader
        from mvsanywhere.datasets.colmap_dataset import ColmapDataset, rwm
        from mvsanywhere.experiment_modules.sr_depth_model import DepthModel
        from mvsanywhere.utils.geometry_utils import NormalGenerator

        width, height = image_size(cameras, settings['max_image_size'])
        require(torch.cuda.device_count() == 1, 'Hero 需要绑定恰好一张可见 CUDA GPU。')
        device = torch.cuda.get_device_properties(0)
        if gpu and gpu.startswith('GPU-'):
            require(str(device.uuid).lower() == gpu[4:].lower(), 'Hero 实际 CUDA GPU UUID 不符。')
        torch.set_num_threads(job['threads'])
        torch.manual_seed(0)
        np.random.seed(0)
        torch.hub.set_dir(settings['hub'])
        poses = {
            'images': rwm.read_images_binary(workspace / 'sparse/images.bin'),
            'cameras': rwm.read_cameras_binary(workspace / 'sparse/cameras.bin'),
        }
        require(len(cameras) == len(poses['images']) and all(
            c['image_id'] in poses['images'] and poses['images'][c['image_id']].name == c['name']
            for c in cameras), 'Hero 输入相机与 COLMAP 二进制模型的图像表不一致。')
        sources = select_sources(cameras, poses['images'], job.get('fixed_sources'))
        reference_names = job.get('reference_images', list(sources))
        require(isinstance(reference_names, list) and reference_names and
                all(isinstance(name, str) and name in sources for name in reference_names) and
                len(reference_names) == len(set(reference_names)), 'Hero 参考图子集为空、重复或包含未知图像。')
        reference_sources = {name: sources[name] for name in reference_names}
        (staging / 'test_hero.txt').write_text(''.join(
            'scene:0 ' + ' '.join(str(by_name[n]['image_id']) for n in [name, *group]) + '\n'
            for name, group in reference_sources.items()), encoding='ascii')

        class WorkspaceDataset(ColmapDataset):
            def load_capture_poses(self, scan_id):
                self.capture_poses[scan_id] = poses

            def get_high_res_color_filepath(self, scan_id, frame_id):
                return str(workspace / 'images' / by_id[str(frame_id)]['name'])

        checkpoint = torch.load(settings['checkpoint'], map_location='cpu', weights_only=False, mmap=True)
        options = configure_checkpoint_options(checkpoint)
        require(not options.fast_cost_volume, 'Hero checkpoint 的代价体配置不符。')
        hub_load = torch.hub.load
        dino_source_path = Path(settings['hub']) / 'facebookresearch_dinov2_main'
        if settings.get('dino_source_archive'):
            extract_archive(settings['dino_source_archive'], dino_source_path)
        require((dino_source_path / 'hubconf.py').is_file(), 'Hero 缺少已准备的 DINOv2 源码缓存。')
        dino_source = str(dino_source_path)

        def local_dino(repo, name, *args, **kwargs):
            require(repo == 'facebookresearch/dinov2', f'Hero 请求了未知的 Torch Hub 仓库：{repo}')
            return hub_load(dino_source, name, *args, source='local', **kwargs)

        with patch.object(torch.hub, 'load', local_dino):
            model = DepthModel(options).cuda().eval()
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        del checkpoint
        model.depth_decoder.set_prediction_scale(1.0)
        dataset = WorkspaceDataset(str(staging), 'test', '_hero.txt', limit_to_scan_id='scene:0',
            tuple_info_file_location=str(staging), num_images_in_tuple=5, image_width=width, image_height=height,
            prediction_scale=1.0, matching_scale=options.matching_scale, pass_frame_id=True, disable_flip=True)
        require(len(dataset) == len(reference_sources), 'Hero 参考图数量不符。')
        normals = NormalGenerator(height, width).cuda().eval()
        stereo = workspace / 'stereo'
        for folder in ('depth_maps', 'normal_maps'):
            (stereo / folder).mkdir(parents=True, exist_ok=True)
        (stereo / 'fusion.cfg').write_text('\n'.join(reference_sources) + '\n', encoding='utf-8')
        report = dict(backend='mvsanywhere_hero', official_commit=COMMIT, asset_sha256=asset_hashes,
            torch=torch.__version__, cuda=torch.version.cuda, gpu_name=device.name,
            gpu_uuid=str(device.uuid), image_size=[width, height], depth_units='COLMAP camera Z in SfM units',
            source_selection='fixed' if job.get('fixed_sources') is not None else 'shared_sparse_tracks',
            depth_range_mode=range_mode, refinement_steps=refinement_steps, fusion_filename_suffix=SUFFIX, views={})
        with torch.inference_mode():
            for current, source in DataLoader(dataset, batch_size=1, num_workers=0):
                camera = by_id[current['frame_id_string'][0]]
                name = camera['name']
                source_names = [by_id[ids[0]]['name'] for ids in source['frame_id_string']]
                require(set(source_names) == set(sources[name]) and len(source_names) == 4,
                        f'Hero 实际源图与登记不符：{name}')
                scale = np.array([width / camera['WH'][0], height / camera['WH'][1], 1])[:, None]
                K = current['K_s0_b44'][0, :3, :3].numpy()
                pose = current['cam_T_world_b44'][0].numpy()
                np.testing.assert_allclose(K, np.asarray(camera['K']) * scale, atol=1e-6, rtol=1e-6)
                np.testing.assert_allclose(pose[:3], camera['cam_from_world'], atol=1e-6, rtol=1e-6)
                current = {k: v.cuda().float() for k, v in current.items() if torch.is_tensor(v)}
                source = {k: v.cuda().float() for k, v in source.items() if torch.is_tensor(v)}
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                bounds = depth_ranges.get(name)
                prediction = predict_with_depth_range(model, current, source, refinement_steps, bounds, return_mask=True)
                tensor = prediction['depth_pred_s0_b1hw']
                depth = tensor[0, 0].cpu().numpy()
                require(depth.shape == (height, width) and np.isfinite(depth).all() and (depth > 0).all(),
                        f'Hero 深度网格含无效值：{name}')
                normal = -normals(tensor, current['invK_s0_b44'])[0].permute(1, 2, 0).cpu().numpy()
                with Image.open(masks / (name + '.png')) as mask:
                    valid = np.asarray(mask.convert('L').resize((width, height), Image.Resampling.NEAREST)) > 127
                valid &= np.isfinite(normal).all(axis=-1) & (np.linalg.norm(normal, axis=-1) > 0)
                raw = results / (name + '.npz')
                raw.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(raw, depth=depth, K=K, cam_from_world=pose)
                for folder, data in [('depth_maps', np.where(valid, depth, 0)),
                                     ('normal_maps', np.where(valid[..., None], normal, 0))]:
                    output = stereo / folder / f'{name}.{SUFFIX}.bin'
                    output.parent.mkdir(parents=True, exist_ok=True)
                    write_map(output, data)
                report['views'][name] = dict(sources=source_names, valid_fusion_pixels=int(valid.sum()),
                    seconds=time.monotonic() - start, torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    depth_range_source='silhouette_hull' if bounds is not None else 'auto',
                    depth_range=[float(current['min_depth'].item()), float(current['max_depth'].item())])
                print('Hero', name, report['views'][name], flush=True)
                del current, source, prediction, tensor
        require(set(report['views']) == set(reference_sources), 'Hero 深度输出缺少视图。')
    (results / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    infer(json.loads(parser.parse_args().job.read_text(encoding='utf-8')))
