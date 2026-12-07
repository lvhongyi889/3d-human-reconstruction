"""Generate frozen, foreground-gated COLMAP camera-Z labels, one scan at a time."""
import argparse
import hashlib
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

SIZE = (768, 1024)
NAMES = [f'view_{i:03d}.png' for i in range(36)]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def depth_map(path):
    with path.open('rb') as f:
        header = b''
        while header.count(b'&') < 3:
            part = f.read(1)
            if not part or len(header) > 64:
                raise ValueError(f'Invalid COLMAP depth header: {path}')
            header += part
        w, h, c = map(int, header[:-1].split(b'&'))
        assert (w, h, c) == (*SIZE, 1)
        return np.fromfile(f, dtype='<f4').reshape(h, w)


def filter_depth(name, sources, cameras, depths, masks, near, far):
    depth = depths[name]
    valid = masks[name] & np.isfinite(depth) & (depth >= near) & (depth <= far)
    y, x = np.nonzero(valid)
    uv = np.stack((x+.5, y+.5, np.ones_like(x)), axis=1)
    k, pose = cameras[name]
    xyz = (uv @ np.linalg.inv(k).T * depth[y,x,None] - pose[:,3]) @ pose[:,:3]
    support = np.ones(len(x), dtype=np.uint8)
    reprojection = np.zeros(len(x), dtype=np.float32)
    relative = np.zeros(len(x), dtype=np.float32)
    for other in sources[name]:
        sk, sp = cameras[other]
        sx = xyz @ sp[:,:3].T + sp[:,3]
        z = sx[:,2]
        projected = sx @ sk.T
        source_uv = projected[:,:2] / np.maximum(z[:,None], 1e-8)
        ix, iy = np.floor(source_uv).astype(np.int64).T
        ok = (z > 0) & (ix >= 0) & (ix < SIZE[0]) & (iy >= 0) & (iy < SIZE[1])
        ids = np.flatnonzero(ok)
        if not len(ids):
            continue
        iz = depths[other][iy[ids],ix[ids]]
        acceptable = masks[other][iy[ids],ix[ids]] & np.isfinite(iz) & (iz >= near) & (iz <= far)
        ids, iz = ids[acceptable], iz[acceptable]
        # Back-project the sampled source pixel, then check the round trip on the reference image.
        rays = np.column_stack((ix[ids]+.5, iy[ids]+.5, np.ones(len(ids)))) @ np.linalg.inv(sk).T
        world = (rays * iz[:,None] - sp[:,3]) @ sp[:,:3]
        mapped = world @ pose[:,:3].T + pose[:,3]
        pixel = mapped @ k.T
        err = np.linalg.norm(pixel[:,:2]/np.maximum(pixel[:,2,None], 1e-8)-uv[ids,:2], axis=1)
        rel = np.abs(mapped[:,2]-depth[y[ids],x[ids]]) / depth[y[ids],x[ids]]
        ok = (mapped[:,2] > 0) & (err <= 1.) & (rel <= .01)
        support[ids[ok]] += 1
        reprojection[ids[ok]] = np.maximum(reprojection[ids[ok]], err[ok])
        relative[ids[ok]] = np.maximum(relative[ids[ok]], rel[ok])
    keep = support >= 3
    return y[keep], x[keep], support[keep], reprojection[keep], relative[keep]


def prepare(archive, output, scratch, session, mask_sha, threads):
    scan = archive.stem
    dest = output / scan
    if (dest / 'frozen.json').is_file():
        return json.loads((dest / 'frozen.json').read_text())
    with tempfile.TemporaryDirectory(dir=scratch, prefix=f'{scan}-') as temporary:
        tmp = Path(temporary)
        raw, masks_dir, model_dir, dense, publish = (tmp / x for x in ('rgb','masks','models','dense','publish'))
        for folder in (raw,masks_dir,model_dir,dense,publish):
            folder.mkdir()
        with ZipFile(archive) as zipped:
            if set(zipped.namelist()) != set(NAMES + ['render_receipt.json']):
                raise ValueError(f'Invalid archive entries for {scan}')
            zipped.extractall(raw)
        receipt = json.loads((raw/'render_receipt.json').read_text())
        assert receipt['scan'] == scan
        masks = {}
        for name in NAMES:
            assert sha(raw/name) == receipt['images'][name]
            with Image.open(raw/name) as image:
                assert image.size == SIZE
                mask = np.array(session.predict(image.convert('RGB'))[0].convert('L')) >= 160
            if not .005 < mask.mean() < .995:
                raise ValueError(f'Invalid U2Net mask: {scan}/{name}')
            masks[name] = mask
            Image.fromarray(mask.astype(np.uint8)*255).save(masks_dir/(name+'.png'))
        print(f'{scan} masks complete', flush=True)
        db = str(tmp/'database.db')
        extraction = colmap.FeatureExtractionOptions(max_image_size=SIZE[1], num_threads=threads)
        extraction.sift.max_num_features = 8192
        colmap.extract_features(db, str(raw), image_names=NAMES, camera_mode=colmap.CameraMode.SINGLE,
            reader_options=colmap.ImageReaderOptions(camera_model='PINHOLE', mask_path=str(masks_dir)),
            extraction_options=extraction, device=colmap.Device.cuda)
        match = colmap.FeatureMatchingOptions(num_threads=threads, guided_matching=True)
        colmap.match_exhaustive(db, match, device=colmap.Device.cuda)
        options = colmap.IncrementalPipelineOptions(num_threads=threads, min_num_matches=12, random_seed=20261203)
        options.mapper.init_min_num_inliers = 50
        options.mapper.abs_pose_min_num_inliers = 15
        options.mapper.abs_pose_min_inlier_ratio = .20
        options.mapper.max_reg_trials = 6
        attempts, chosen = [], None
        for method in ('incremental','global'):
            target = model_dir/method
            target.mkdir()
            if method == 'incremental':
                models = colmap.incremental_mapping(db, str(raw), str(target), options=options)
            else:
                models = colmap.global_mapping(db, str(raw), str(target),
                    options=colmap.GlobalPipelineOptions(num_threads=threads,min_num_matches=12,random_seed=20261203))
            for model_id, candidate in sorted(models.items(), key=lambda p:-p[1].num_reg_images()):
                reg = candidate.num_reg_images()
                errors = [point.error for point in candidate.points3D.values()]
                median = float(np.median(errors)) if errors else float('inf')
                attempts.append((method,reg,median))
                if reg==36 and np.isfinite(median) and median<=1.:
                    chosen = method, target/str(model_id), candidate, median
                    break
            if chosen:
                break
        if not chosen:
            # Re-extract for low-texture views. Camera initialization still comes from the RGB matches.
            rescue_db = str(tmp/'database_retry.db')
            stronger = colmap.FeatureExtractionOptions(max_image_size=SIZE[1], num_threads=threads)
            stronger.sift.max_num_features = 8192
            stronger.sift.peak_threshold = .003
            stronger.sift.domain_size_pooling = True
            colmap.extract_features(rescue_db, str(raw), image_names=NAMES, camera_mode=colmap.CameraMode.SINGLE,
                reader_options=colmap.ImageReaderOptions(camera_model='PINHOLE', mask_path=str(masks_dir)),
                extraction_options=stronger, device=colmap.Device.cpu)
            colmap.match_exhaustive(rescue_db, match, device=colmap.Device.cuda)
            target = model_dir/'incremental_dsp_sift'
            target.mkdir()
            options.mapper.init_min_num_inliers = 40
            options.mapper.abs_pose_min_num_inliers = 12
            options.mapper.abs_pose_min_inlier_ratio = .18
            for model_id,candidate in colmap.incremental_mapping(rescue_db,str(raw),str(target),options=options).items():
                reg = candidate.num_reg_images()
                errors = [point.error for point in candidate.points3D.values()]
                median = float(np.median(errors)) if errors else None
                attempts.append(('incremental_dsp_sift',reg,median))
                if reg==36 and median is not None and np.isfinite(median) and median<=1.:
                    chosen = 'incremental_dsp_sift',target/str(model_id),candidate,median
                    break
        if not chosen:
            raise ValueError(f'SfM quality gate failed for {scan}: {attempts}')
        method, sparse_model, rec, reprojection = chosen
        colmap.undistort_images(str(dense), str(sparse_model), str(raw),
            num_patch_match_src_images=4, undistort_options=colmap.UndistortCameraOptions(max_image_size=SIZE[1]))
        fitted = colmap.Reconstruction(str(dense/'sparse'))
        cameras, tracks, z_values, center = {}, {}, {}, {}
        fallback_bounds = []
        all_points = np.array([point.xyz for point in fitted.points3D.values()])
        for image in fitted.images.values():
            cam, name = image.camera, image.name
            pose = np.asarray(image.cam_from_world().matrix())
            k = np.asarray(cam.calibration_matrix())
            with Image.open(dense/'images'/name) as photo:
                if photo.size != SIZE or (cam.width,cam.height) != SIZE:
                    raise ValueError('Undistortion changed the native grid')
            if not np.allclose(k, rec.images[image.image_id].camera.calibration_matrix(), atol=1e-5):
                raise ValueError('PINHOLE undistortion changed the pixel grid; mask warp required')
            cameras[name] = k, pose
            center[name] = -pose[:,:3].T @ pose[:,3]
            tracks[name] = {p.point3D_id for p in image.points2D if p.has_point3D()}
            points = np.array([fitted.points3D[idx].xyz for idx in tracks[name]]).reshape(-1,3)
            z = points @ pose[2,:3] + pose[2,3]
            z_values[name] = z[z>0]
            if len(z_values[name]) < 20:
                projected = (all_points @ pose[:,:3].T + pose[:,3]) @ k.T
                front = projected[:,2] > 0
                projected = projected[front]
                x,y = np.floor(projected[:,:2]/projected[:,2,None]).astype(int).T
                in_frame = (x>=0)&(x<SIZE[0])&(y>=0)&(y<SIZE[1])
                ids = np.flatnonzero(in_frame)
                ids = ids[masks[name][y[ids],x[ids]]]
                z_values[name] = projected[ids,2]
                fallback_bounds.append(name)
                if len(z_values[name]) < 20:
                    raise ValueError(f'Insufficient projected SfM landmarks for bounds: {scan}/{name}')
        sources = {}
        bounds = []
        for name in NAMES:
            candidates = [(len(tracks[name] & tracks[other]), other) for other in NAMES
                          if other != name and np.linalg.norm(center[name]-center[other]) > 1e-8]
            sources[name] = [other for count, other in sorted(candidates, key=lambda x:(-x[0],x[1]))[:4] if count]
            if len(sources[name]) != 4:
                raise ValueError(f'Fewer than four covisible source views: {scan}/{name}')
            lo, hi = np.quantile(z_values[name], [.005,.995])
            margin = .25 * (hi-lo)
            bounds.append((max(.1*lo,lo-margin), hi+margin))
        near, far = float(min(x[0] for x in bounds)), float(max(x[1] for x in bounds))
        scale = float(np.median(np.concatenate(list(z_values.values()))))
        (dense/'stereo/patch-match.cfg').write_text(''.join(f'{name}\n{", ".join(sources[name])}\n' for name in NAMES))
        options = colmap.PatchMatchOptions(max_image_size=SIZE[1], gpu_index='0', depth_min=near,
            depth_max=far, geom_consistency=True, filter=True, filter_min_num_consistent=2)
        print(f'{scan} SfM 36/36 median error {reprojection:.3f}px; starting dense MVS', flush=True)
        colmap.patch_match_stereo(str(dense), options=options)
        depths = {name:depth_map(dense/'stereo/depth_maps'/(name+'.geometric.bin')) for name in NAMES}
        (publish/'labels').mkdir()
        (publish/'images').mkdir()
        (publish/'masks').mkdir()
        coverage, rejected_references = {}, {}
        for name in NAMES:
            y,x,support,error,relative = filter_depth(name,sources,cameras,depths,masks,near,far)
            if not len(y):
                rejected_references[name] = 'no_pixel_passed_consistency_filter'
            elif not all(((y%stride == 0)&(x%stride == 0)).any() for stride in (8,4,2)):
                rejected_references[name] = 'empty_supervision_at_one_or_more_pyramid_levels'
            else:
                indices = (y*SIZE[0]+x).astype(np.uint32)
                np.savez_compressed(publish/'labels'/(name+'.npz'), indices=indices,
                    depth=(depths[name][y,x]/scale).astype(np.float32), support=support,
                    reprojection=error.astype(np.float16), relative_depth=relative.astype(np.float16))
            source = dense/'images'/name
            shutil.copyfile(source, publish/'images'/name)
            shutil.copyfile(masks_dir/(name+'.png'), publish/'masks'/(name+'.png'))
            coverage[name] = len(y)/int(masks[name].sum())
        eligible = [name for name in NAMES if name not in rejected_references]
        if not eligible:
            raise ValueError(f'All 36 views lack usable depth supervision: {scan}')
        dump(publish/'capture.json', dict(sample=scan, raster_pixel_center=.5, resolution_wh=list(SIZE),
            sources=sources, depth_bounds=[near/scale,far/scale], sfm_scale=scale,
            cameras=[dict(name=name, WH=list(SIZE), K=k.tolist(), cam_from_world=np.column_stack((pose[:,:3],pose[:,3]/scale)).tolist())
                     for name,(k,pose) in sorted(cameras.items())]))
        shutil.copyfile(raw/'render_receipt.json', publish/'render_receipt.json')
        files = {p.relative_to(publish).as_posix():sha(p) for p in publish.rglob('*') if p.is_file()}
        frozen = dict(scan=scan, registered_views=36, sfm_median_reprojection_pixels=reprojection,
            sfm_mapper=method, sfm_guided_matching=True,
            sfm_attempts=[(name,count,error if error is not None and np.isfinite(error) else None)
                          for name,count,error in attempts],
            sparse_bounds_fallback_views=fallback_bounds,
            colmap_version=colmap.__version__, rembg_model_sha256=mask_sha,
            resolution_wh=list(SIZE), depth_type='camera_Z_COLMAP_PatchMatch_filtered',
            patchmatch_options=options.todict(), reprojection_limit_px=1., relative_depth_limit=.01,
            camera_support_including_reference=3, foreground_coverage=coverage,
            eligible_references=eligible, rejected_references=rejected_references, hashes=files)
        dump(publish/'frozen.json', frozen)
        publish.rename(dest)
        return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--scan', action='append')
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    root = args.root.resolve()
    os.environ['U2NET_HOME'] = str(root/'mask_models')
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    from rembg import new_session
    mask_sha = sha(root/'mask_models/u2net_human_seg.onnx')
    session = new_session('u2net_human_seg', providers=['CPUExecutionProvider'])
    assert colmap.has_cuda
    output, scratch, errors = (root / name for name in ('prepared','scratch','errors'))
    for folder in (output,scratch,errors):
        folder.mkdir(exist_ok=True)
    archives = [root/'rgb_inbox'/f'{scan}.zip' for scan in args.scan] if args.scan else sorted((root/'rgb_inbox').glob('*.zip'))
    failed = False
    for archive in archives:
        started = time.monotonic()
        try:
            result = prepare(archive,output,scratch,session,mask_sha,args.threads)
            avg = np.mean(list(result['foreground_coverage'].values()))
            print(f'{archive.stem} frozen: coverage {avg:.2%}, {time.monotonic()-started:.1f}s', flush=True)
        except Exception as exc:
            failed = True
            dump(errors/(archive.stem+'.json'), dict(scan=archive.stem,error=str(exc)))
            print(f'{archive.stem} FAILED: {exc!r}', flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
