"""Repair archived training and validation scans in separate sparse and dense queues."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import pycolmap as colmap

from prepare_pseudo import NAMES, SIZE, depth_map, dump, filter_depth, sha


GROUPS = {
    'registration': ('0780', '0132 0204 0208 0210 0255 0401 0436 0441 0594 0596 0597 0608'),
    'covisibility': ('0342', '0286 0309 0362 0371 0413 0430 0527 0572 0582 0588'),
    'bounds': ('0320', '0134 0459 0506 0553 0649 0739'),
    'depth': ('0199', ''),
}
REPAIR_CATEGORIES = {*GROUPS, 'fragmented_sfm', 'reprojection'}


def read(path):
    return json.loads(path.read_text())


def calibrate(recon):
    registered = {recon.image(i).name for i in recon.reg_image_ids()}
    missing = sorted(set(NAMES) - registered)
    errors = [float(point.error) for point in recon.points3D.values()]
    median = float(np.median(errors)) if errors and np.isfinite(errors).all() else None
    if missing or median is None or median > 1:
        return None, dict(missing=missing, median=median)
    tracks, cameras, centers, z_values, weak = {}, {}, {}, {}, []
    all_points = np.array([point.xyz for point in recon.points3D.values()])
    for image in recon.images.values():
        name = image.name
        pose = np.asarray(image.cam_from_world().matrix())
        k = np.asarray(image.camera.calibration_matrix())
        cameras[name] = (k, pose)
        centers[name] = -pose[:, :3].T @ pose[:, 3]
        tracks[name] = {p.point3D_id for p in image.points2D if p.has_point3D()}
        points = np.array([recon.points3D[i].xyz for i in tracks[name]]).reshape(-1, 3)
        z = points @ pose[2, :3] + pose[2, 3]
        z_values[name] = z[z > 0]
        if len(z_values[name]) < 20:
            weak.append(name)
    return (cameras, centers, tracks, z_values, weak, all_points), dict(missing=[], median=median)


def choose_geometry(recon, masks):
    values, report = calibrate(recon)
    if values is None:
        return None, report
    cameras, centers, tracks, z_values, weak, all_points = values
    for name in weak:
        k, pose = cameras[name]
        xyz = all_points @ pose[:, :3].T + pose[:, 3]
        xyz = xyz[xyz[:, 2] > 0]
        uv = xyz @ k.T
        x, y = np.floor(uv[:, :2] / uv[:, 2, None]).astype(int).T
        ids = np.flatnonzero((x >= 0) & (x < SIZE[0]) & (y >= 0) & (y < SIZE[1]))
        z_values[name] = xyz[ids[masks[name][y[ids], x[ids]]], 2]
    report['weak_depth_ranges'] = {n: len(z_values[n]) for n in NAMES if len(z_values[n]) < 20}
    ranked = {}
    for name in NAMES:
        candidates = ((len(tracks[name] & tracks[other]), other) for other in NAMES
                      if other != name and np.linalg.norm(centers[name] - centers[other]) > 1e-8)
        ranked[name] = [other for count, other in sorted(candidates, key=lambda row: (-row[0], row[1])) if count]
    report['weak_covisibility'] = {n: len(ranked[n]) for n in NAMES if len(ranked[n]) < 4}
    if report['weak_depth_ranges'] or report['weak_covisibility']:
        return None, report
    lows, highs = [], []
    for name in NAMES:
        lo, hi = np.quantile(z_values[name], [.005, .995])
        margin = .25 * (hi - lo)
        lows.append(max(.1 * lo, lo - margin))
        highs.append(hi + margin)
    scale = float(np.median(np.concatenate(list(z_values.values()))))
    return dict(
        bounds=[float(min(lows)), float(max(highs))], scale=scale, fallback=sorted(weak),
        sources={n: ranked[n][:4] for n in NAMES}, expanded_sources={n: ranked[n][:7] for n in NAMES},
        cameras={n: [k.tolist(), pose.tolist()] for n, (k, pose) in cameras.items()},
    ), report


def robust_bundle_adjust(recon, threads):
    options = colmap.BundleAdjustmentOptions()
    options.ceres.loss_function_type = colmap.LossFunctionType.CAUCHY
    options.ceres.loss_function_scale = 1.5
    options.ceres.solver_options.num_threads = threads
    colmap.bundle_adjustment(recon, options)
    recon.update_point_3d_errors()
    return options


def sparse(root, work, scan, kind, session, threads):
    stage = work / scan
    stage.mkdir(exist_ok=True)
    raw, mask_dir, dense = [stage / name for name in ('rgb', 'masks', 'dense')]
    raw.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    with ZipFile(root / 'rgb_inbox' / f'{scan}.zip') as zipped:
        if set(zipped.namelist()) != set(NAMES + ['render_receipt.json']):
            raise ValueError('Unexpected RGB archive entries')
        zipped.extractall(raw)
    receipt = read(raw / 'render_receipt.json')
    if receipt['scan'] != scan:
        raise ValueError('Wrong scan in RGB receipt')
    masks = {}
    for name in NAMES:
        if sha(raw / name) != receipt['images'][name]:
            raise ValueError(f'RGB hash mismatch: {name}')
        with Image.open(raw / name) as image:
            if image.size != SIZE:
                raise ValueError(f'Unexpected image size: {name}')
            mask = np.asarray(session.predict(image.convert('RGB'))[0].convert('L')) >= 160
        if not .005 < mask.mean() < .995:
            raise ValueError(f'Invalid foreground mask: {name}')
        masks[name] = mask
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_dir / (name + '.png'))

    attempts = []
    modes = ('baseline_sift', 'strong_dsp', 'contrast_dsp') if kind == 'depth' else ('strong_dsp', 'contrast_dsp')
    for mode in modes:
        with tempfile.TemporaryDirectory(dir=stage, prefix='sfm-') as temp:
            temp = Path(temp)
            images = raw
            if mode == 'contrast_dsp':
                images = temp / 'contrast'
                images.mkdir()
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                for name in NAMES:
                    gray = cv2.imread(str(raw / name), cv2.IMREAD_GRAYSCALE)
                    if not cv2.imwrite(str(images / name), clahe.apply(gray)):
                        raise OSError(f'Could not write feature input: {name}')
            db = temp / 'features.db'
            extraction = colmap.FeatureExtractionOptions(max_image_size=SIZE[1], num_threads=threads)
            if mode != 'baseline_sift':
                extraction.sift.max_num_features = 16000
                extraction.sift.peak_threshold = .0015
                extraction.sift.domain_size_pooling = True
                extraction.sift.estimate_affine_shape = mode == 'contrast_dsp'
            colmap.extract_features(db, images, image_names=NAMES, camera_mode=colmap.CameraMode.SINGLE,
                reader_options=colmap.ImageReaderOptions(camera_model='PINHOLE', mask_path=str(mask_dir)),
                extraction_options=extraction, device=colmap.Device.cpu)
            match = colmap.FeatureMatchingOptions(num_threads=threads, guided_matching=True)
            colmap.match_exhaustive(db, match, device=colmap.Device.cpu)
            opts = colmap.IncrementalPipelineOptions(num_threads=threads, min_num_matches=12, random_seed=20261203)
            opts.mapper.init_min_num_inliers = 40
            opts.mapper.abs_pose_min_num_inliers = 12
            opts.mapper.abs_pose_min_inlier_ratio = .18
            opts.mapper.max_reg_trials = 12
            models = temp / 'models'
            models.mkdir()
            candidates = sorted(colmap.incremental_mapping(db, raw, models, options=opts).items(),
                                key=lambda item: -item[1].num_reg_images())

            def accept(method, recon):
                geometry, report = choose_geometry(recon, masks)
                attempts.append(dict(method=method, **report))
                dump(stage / 'sparse_attempts.json', attempts)
                print(scan, method, report, flush=True)
                if geometry is None:
                    return False
                model = stage / 'accepted_model'
                model.mkdir(exist_ok=True)
                recon.write(str(model))
                colmap.undistort_images(dense, model, raw, num_patch_match_src_images=4,
                    undistort_options=colmap.UndistortCameraOptions(max_image_size=SIZE[1]), num_threads=threads)
                fitted = colmap.Reconstruction(str(dense / 'sparse'))
                for image in fitted.images.values():
                    k, _ = geometry['cameras'][image.name]
                    if (image.camera.width, image.camera.height) != SIZE or not np.allclose(
                            k, image.camera.calibration_matrix(), atol=1e-5):
                        raise ValueError(f'Unexpected undistorted image grid: {image.name}')
                    with Image.open(dense / 'images' / image.name) as photo:
                        if photo.size != SIZE:
                            raise ValueError(f'Unexpected undistorted image size: {image.name}')
                dump(stage / 'ready.json', dict(scan=scan, kind=kind, mapper=method,
                    median=report['median'], **geometry))
                return True

            for ident, recon in candidates:
                if accept(mode, recon):
                    return
                if kind == 'reprojection' and recon.num_reg_images() == len(NAMES):
                    options = robust_bundle_adjust(recon, threads)
                    if accept(mode + '_robust_bundle_adjustment', recon):
                        return
                    observations = colmap.ObservationManager(recon)
                    removed = observations.filter_points3D(3., opts.mapper.filter_min_tri_angle, set(recon.points3D))
                    print(scan, 'filtered inconsistent sparse observations', removed, flush=True)
                    colmap.bundle_adjustment(recon, options)
                    recon.update_point_3d_errors()
                    if accept(mode + '_robust_filtered', recon):
                        return
                if ident != candidates[0][0] or recon.num_reg_images() < 30:
                    continue
                refined = temp / 'refined'
                refined.mkdir()
                if recon.num_reg_images() != 36:
                    refined_models = colmap.incremental_mapping(db, raw, refined,
                        options=opts, input_path=models / str(ident))
                    for candidate in refined_models.values():
                        if candidate.num_reg_images() == 36:
                            colmap.bundle_adjustment(candidate)
                            if accept(mode + '_continued', candidate):
                                return
                else:
                    candidate = colmap.triangulate_points(recon, db, raw, refined,
                        clear_points=False, options=opts, refine_intrinsics=True)
                    colmap.bundle_adjustment(candidate)
                    if accept(mode + '_retriangulated', candidate):
                        return
            if kind == 'fragmented_sfm':
                global_models = temp / 'global'
                global_models.mkdir()
                options = colmap.GlobalPipelineOptions(num_threads=threads, min_num_matches=12, random_seed=20261203)
                for recon in colmap.global_mapping(db, raw, global_models, options=options).values():
                    if accept(mode + '_global', recon):
                        return
    raise ValueError('No candidate met registration, depth range and covisibility gates')


def dense(root, work, scan, mask_sha):
    stage = work / scan
    info = read(stage / 'ready.json')
    directory = stage / 'dense'
    near, far = info['bounds']
    scale = info['scale']
    masks = {name: np.asarray(Image.open(stage / 'masks' / (name + '.png')).convert('L')) > 0 for name in NAMES}
    cameras = {n: (np.array(k), np.array(pose)) for n, (k, pose) in info['cameras'].items()}
    source_sets = [info['sources']]
    if info['kind'] == 'depth':
        source_sets.append(info['expanded_sources'])
    for attempt, match_sources in enumerate(source_sets):
        (directory / 'stereo/patch-match.cfg').write_text(''.join(
            f'{n}\n{", ".join(match_sources[n])}\n' for n in NAMES))
        if attempt:
            for name in ('depth_maps', 'normal_maps', 'consistency_graphs'):
                for product in (directory / 'stereo' / name).glob('*.bin'):
                    product.unlink()
        opts = colmap.PatchMatchOptions(max_image_size=SIZE[1], gpu_index='0', depth_min=near,
            depth_max=far, geom_consistency=True, filter=True, filter_min_num_consistent=2)
        print(scan, 'PatchMatch attempt', attempt + 1, flush=True)
        colmap.patch_match_stereo(directory, options=opts)
        depths = {n: depth_map(directory / 'stereo/depth_maps' / (n + '.geometric.bin')) for n in NAMES}
        coverage, rejected, statistics = {}, {}, {}
        with tempfile.TemporaryDirectory(dir=stage, prefix='labels-') as tmp:
            publish = Path(tmp) / scan
            for name in ('images', 'masks', 'labels'):
                (publish / name).mkdir(parents=True, exist_ok=True)
            for name in NAMES:
                y, x, support, error, relative = filter_depth(name, info['sources'], cameras, depths, masks, near, far)
                pyramid = {str(stride): int(((y % stride == 0) & (x % stride == 0)).sum()) for stride in (8, 4, 2)}
                valid = np.isfinite(depths[name]) & (depths[name] >= near) & (depths[name] <= far)
                statistics[name] = dict(patchmatch_valid=int(valid.sum()), foreground_valid=int((valid & masks[name]).sum()),
                    consistency_valid=len(y), pyramid=pyramid)
                coverage[name] = len(y) / int(masks[name].sum())
                if not len(y) or not all(pyramid.values()):
                    rejected[name] = ('no_pixel_passed_consistency_filter' if not len(y)
                                      else 'empty_supervision_at_one_or_more_pyramid_levels')
                    continue
                np.savez_compressed(publish / 'labels' / (name + '.npz'),
                    indices=(y * SIZE[0] + x).astype(np.uint32), depth=(depths[name][y, x] / scale).astype(np.float32),
                    support=support, reprojection=error.astype(np.float16), relative_depth=relative.astype(np.float16))
            dump(stage / f'depth_diagnostics_{attempt + 1}.json', statistics)
            eligible = [n for n in NAMES if n not in rejected]
            if not eligible:
                continue
            for name in NAMES:
                shutil.copyfile(directory / 'images' / name, publish / 'images' / name)
                shutil.copyfile(stage / 'masks' / (name + '.png'), publish / 'masks' / (name + '.png'))
            dump(publish / 'capture.json', dict(sample=scan, raster_pixel_center=.5,
                resolution_wh=list(SIZE), sources=info['sources'], depth_bounds=[near / scale, far / scale],
                sfm_scale=scale, cameras=[dict(name=n, WH=list(SIZE), K=k.tolist(),
                    cam_from_world=np.column_stack((pose[:, :3], pose[:, 3] / scale)).tolist())
                    for n, (k, pose) in sorted(cameras.items())]))
            receipt = publish / 'render_receipt.json'
            shutil.copyfile(stage / 'rgb' / receipt.name, receipt)
            with ZipFile(root / 'rgb_inbox' / f'{scan}.zip') as original:
                if receipt.read_bytes() != original.read(receipt.name):
                    raise ValueError('RGB receipt changed before publication')
            files = {p.relative_to(publish).as_posix(): sha(p) for p in publish.rglob('*') if p.is_file()}
            dump(publish / 'frozen.json', dict(scan=scan, registered_views=36,
                sfm_median_reprojection_pixels=info['median'], sfm_mapper=info['mapper'], sfm_guided_matching=True,
                sparse_bounds_fallback_views=info['fallback'], colmap_version=colmap.__version__,
                rembg_model_sha256=mask_sha, resolution_wh=list(SIZE), depth_type='camera_Z_COLMAP_PatchMatch_filtered',
                patchmatch_options=opts.todict(), patchmatch_source_counts={n: len(match_sources[n]) for n in NAMES},
                reprojection_limit_px=1., relative_depth_limit=.01, camera_support_including_reference=3,
                foreground_coverage=coverage, eligible_references=eligible, rejected_references=rejected, hashes=files))
            target = root / 'prepared' / scan
            if not target.exists():
                publish.rename(target)
            elif not (target / 'frozen.json').is_file():
                raise ValueError(f'Unverified destination already exists: {target}')
            print(scan, 'frozen', len(eligible), 'references', flush=True)
            return
    raise ValueError('All 36 views lack usable depth supervision; see depth diagnostics')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('sparse', 'dense'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--queue', type=Path, help='JSON mapping from scan ID to repair category')
    args = parser.parse_args()
    root, work = args.root.resolve(), args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    mask_file = root / 'mask_models/u2net_human_seg.onnx'
    training = set(read(root / 'splits/train.json'))
    if args.queue:
        validation = set(read(root / 'splits/validation.json'))
        scope = training | validation
        queue = read(args.queue)
        if not isinstance(queue, dict) or not queue or set(queue) - scope or set(queue.values()) - REPAIR_CATEGORIES:
            parser.error('queue must map current training or validation scan IDs to repair categories')
        if args.pilot_only:
            parser.error('--pilot-only is only available for the default queue')
        jobs = [(kind, scan) for scan, kind in queue.items()]
    else:
        scope = training
        pilots = [(kind, pilot) for kind, (pilot, _) in GROUPS.items()]
        batch = [(kind, scan) for kind, (_, scans) in GROUPS.items() for scan in scans.split()]
        jobs = pilots + ([] if args.pilot_only else batch)
    mask_sha = sha(mask_file)
    os.environ['U2NET_HOME'] = str(mask_file.parent)
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    cv2.setNumThreads(1)
    if args.phase == 'sparse':
        from rembg import new_session
        session = new_session('u2net_human_seg', providers=['CPUExecutionProvider'])
    else:
        while read(root / 'workflow_status.json').get('stage') != 'waiting_for_remaining_labels':
            time.sleep(30)
        while not (work / 'sparse_complete.json').is_file():
            time.sleep(30)
    for kind, scan in jobs:
        if scan not in scope or (root / 'prepared' / scan / 'frozen.json').exists():
            continue
        stage = work / scan
        marker = stage / f'{args.phase}_error.json'
        if marker.exists():
            continue
        if args.phase == 'sparse' and (stage / 'ready.json').exists():
            continue
        if not args.queue:
            pilot = GROUPS[kind][0]
            if scan != pilot and not (work / pilot / 'ready.json').exists():
                continue
            if args.phase == 'dense' and scan != pilot and not (root / 'prepared' / pilot / 'frozen.json').exists():
                continue
        if args.phase == 'dense' and not (stage / 'ready.json').is_file():
            continue
        print(scan, args.phase, kind, 'starting', flush=True)
        try:
            if args.phase == 'sparse':
                sparse(root, work, scan, kind, session, args.threads)
            else:
                dense(root, work, scan, mask_sha)
        except Exception as exc:
            stage.mkdir(exist_ok=True)
            dump(marker, dict(scan=scan, error=str(exc)))
            import traceback
            traceback.print_exc()
    if args.phase == 'sparse':
        dump(work / 'sparse_complete.json', dict(pilot_only=args.pilot_only))


if __name__ == '__main__':
    main()
