"""Render the frozen irregular camera schedules into the requested RGB directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'core_pipeline/experiments'))
from render_thuman import orbit, read_obj, unit
from render_thuman_raster import rasterize


def render(task, *, schedule_path=None, report_views=False):
    scan, archive, output = task
    plan_path = schedule_path or HERE / 'render_schedules' / f'{scan}.json'
    plan_bytes = plan_path.read_bytes()
    schedule = json.loads(plan_bytes)
    width, height = schedule['width_height']
    names = [view['name'] for view in schedule['views']]
    assert (width, height) in ((768, 1024), (3072, 4096)) and len(set(names)) == 36
    identity = hashlib.sha256(plan_bytes).hexdigest()
    folder = output / scan
    if folder.is_dir():
        receipt = json.loads((folder / 'render_receipt.json').read_text())
        if receipt['schedule_sha256'] != identity or set(receipt['images']) != set(names):
            raise ValueError(f'Existing render does not match the active schedule: {folder}')
        return scan, 'verified existing', receipt['source_up_axis']
    with tempfile.TemporaryDirectory(prefix=f'.{scan}-', dir=output) as temp:
        temp = Path(temp)
        with ZipFile(archive) as zipped, zipped.open(f'{scan}/{scan}.obj') as source:
            with (temp / 'source.obj').open('wb') as dest:
                shutil.copyfileobj(source, dest)
            with zipped.open(f'{scan}/material0.jpeg') as source_texture, Image.open(source_texture) as image:
                texture = np.asarray(image.convert('RGB'))[::-1].copy()
        vertices, uv, faces, uv_faces = read_obj(temp / 'source.obj')
        (temp / 'source.obj').unlink()
        if not (np.isfinite(vertices).all() and np.isfinite(uv).all() and len(faces)):
            raise ValueError(f'Invalid geometry: {scan}')
        if faces.min() < 0 or faces.max() >= len(vertices) or uv_faces.min() < 0 or uv_faces.max() >= len(uv):
            raise ValueError(f'Invalid OBJ indices: {scan}')
        span = np.ptp(vertices, axis=0)
        # The supplied meshes use Y-up and Z-up counters with their long vertical extent.
        axis = 'z' if span[2] > span[1] else 'y'
        if axis == 'z':
            vertices = vertices[:, [0, 2, 1]] * [1., 1., -1.]
        body_height = np.ptp(vertices[:, 1])
        if body_height <= 0:
            raise ValueError(f'Invalid height: {scan}')
        vertices = (vertices - (vertices.min(axis=0) + vertices.max(axis=0)) / 2) / body_height
        intrinsic = np.asarray(orbit(height, 'three-level-symmetric')[0][0]['K'])
        angles = [np.radians([row['azimuth_degrees'], row['elevation_degrees']]) for row in schedule['views']]
        rotations = []
        for yaw, pitch in angles:
            forward = -np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)])
            right = unit(np.cross(forward, [0, 1, 0]))
            rotations.append(np.array([right, np.cross(forward, right), forward]))
        # Keep the same scan-level camera radius in all views, increasing it only to preserve framing.
        distance = 1.85
        for rotation in rotations:
            x, y, z = (vertices @ rotation.T).T
            distance = max(distance, float(np.max(abs(x)*intrinsic[0,0]/(width/2-8)-z)),
                           float(np.max(abs(y)*intrinsic[1,1]/(height/2-8)-z)))
        pixels = {}
        images = temp / 'capture'
        images.mkdir()
        for view, rotation in zip(schedule['views'], rotations):
            camera_points = vertices @ rotation.T + np.array([0, 0, distance])
            z = camera_points[:, 2].copy()
            if z.min() <= 0:
                raise ValueError(f'Geometry behind camera: {scan}/{view["name"]}')
            projected = (camera_points @ intrinsic.T)[:, :2] / z[:, None]
            rgb, depth = rasterize(projected, z, uv_faces, faces, uv, texture, width, height)
            valid = np.isfinite(depth)
            if not valid.any() or any((valid[0].any(), valid[-1].any(), valid[:, 0].any(), valid[:, -1].any())):
                raise ValueError(f'Empty or clipped silhouette: {scan}/{view["name"]}')
            path = images / view['name']
            Image.fromarray(rgb).save(path, compress_level=2)
            pixels[view['name']] = hashlib.sha256(path.read_bytes()).hexdigest()
            if report_views:
                print(f'{scan} rendered {len(pixels)}/36 {view["name"]}', flush=True)
        (images / 'render_receipt.json').write_text(json.dumps(dict(scan=scan, resolution_wh=[width, height],
            schedule_sha256=identity, source_up_axis=axis, original_xyz_extent=span.tolist(),
            camera_distance_body_heights=distance, images=pixels), indent=2) + '\n')
        for attempt in range(12):
            try:
                images.rename(folder)
                break
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(.25 * (attempt + 1))
    return scan, 'rendered', axis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='Train-only preparation pilot')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = REPO / 'data/thuman21_model/person_packages'
    assignments = json.loads((HERE / 'person_assignments.json').read_text(encoding='utf-8'))
    tasks = [(scan, root / row['zip'], args.output) for role in ('train', 'validation', 'test')
             for row in assignments if row['role'] == role for scan in row['scans']]
    if args.limit:
        # Take one scan per person before taking additional poses from any person.
        tasks = [(row['scans'][0], root / row['zip'], args.output)
                 for row in assignments if row['role'] == 'train'][:args.limit]
    start = time.monotonic()
    first, *remaining = tasks
    print(render(first), flush=True)  # Compile the shared Numba cache before starting child workers.
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        jobs = {workers.submit(render, task): task[0] for task in remaining}
        for index, result in enumerate(as_completed(jobs), 2):
            try:
                print(f'{index}/{len(tasks)} {result.result()}', flush=True)
            except Exception as exc:
                failures.append(dict(scan=jobs[result], error=str(exc)))
                print(f'FAILED {jobs[result]}: {exc}', flush=True)
    print(json.dumps(dict(planned=len(tasks), failures=failures, seconds=time.monotonic()-start)), flush=True)
    return bool(failures)


if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    sys.exit(main())
