"""Rasterize calibrated THuman RGB and camera-Z depth at native resolution."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
import zlib

from numba import njit
import numpy as np
from PIL import Image

from render_thuman import ORBIT_LAYOUTS, capture_metadata, orbit, read_obj


@njit(cache=True)
def rasterize(projected, camera_z, face_uvs, faces, uv, texture, width, height):
    depth = np.full((height, width), np.inf, dtype=np.float32)
    rgb = np.full((height, width, 3), 112, dtype=np.uint8)
    tex_height, tex_width = texture.shape[:2]
    for face_idx in range(len(faces)):
        a, b, c = faces[face_idx]
        x0, y0 = projected[a]
        x1, y1 = projected[b]
        x2, y2 = projected[c]
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-12:
            continue
        left = max(0, int(np.ceil(min(x0, x1, x2) - 0.5)))
        right = min(width - 1, int(np.floor(max(x0, x1, x2) - 0.5)))
        top = max(0, int(np.ceil(min(y0, y1, y2) - 0.5)))
        bottom = min(height - 1, int(np.floor(max(y0, y1, y2) - 0.5)))
        ua, va = uv[face_uvs[face_idx, 0]]
        ub, vb = uv[face_uvs[face_idx, 1]]
        uc, vc = uv[face_uvs[face_idx, 2]]
        za, zb, zc = camera_z[a], camera_z[b], camera_z[c]
        for y in range(top, bottom + 1):
            dy = y + 0.5 - y2
            for x in range(left, right + 1):
                dx = x + 0.5 - x2
                wa = ((y1 - y2) * dx + (x2 - x1) * dy) / denominator
                wb = ((y2 - y0) * dx + (x0 - x2) * dy) / denominator
                wc = 1 - wa - wb
                if min(wa, wb, wc) < -1e-9:
                    continue
                wa, wb, wc = wa / za, wb / zb, wc / zc
                z = 1 / (wa + wb + wc)
                if z >= depth[y, x]:
                    continue
                depth[y, x] = z
                u = min(1.0, max(0.0, (wa * ua + wb * ub + wc * uc) * z)) * (tex_width - 1)
                v = min(1.0, max(0.0, (wa * va + wb * vb + wc * vc) * z)) * (tex_height - 1)
                ix, iy = int(u), int(v)
                ix1, iy1 = min(ix + 1, tex_width - 1), min(iy + 1, tex_height - 1)
                s, t = u - ix, v - iy
                for channel in range(3):
                    lower = (1 - s) * texture[iy, ix, channel] + s * texture[iy, ix1, channel]
                    upper = (1 - s) * texture[iy1, ix, channel] + s * texture[iy1, ix1, channel]
                    rgb[y, x, channel] = np.rint((1 - t) * lower + t * upper)
    return rgb, depth


def render_scan(job):
    source, output, scan, size, layout, source_up_axis = job
    directory = output / scan
    metadata_path = directory / 'capture.json'
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if (metadata['orbit_layout'] != layout or metadata['cameras'][0]['WH'] != [3 * size // 4, size]
                or metadata.get('source_up_axis', 'y') != source_up_axis):
            raise ValueError(f'Capture already exists with different geometry for {scan}')
        return scan
    for name in ('images', 'gt_depth', 'masks'):
        (directory / name).mkdir(parents=True, exist_ok=True)
    scan_path = source / scan
    vertices, uv, faces, face_uvs = read_obj(scan_path / f'{scan}.obj')
    if source_up_axis == 'z':
        # Rotate the native Z-up scan into the Y-up orbit without reflecting it.
        vertices = vertices[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    center = (lower + upper) / 2
    height = upper[1] - lower[1]
    if not np.isfinite(height) or height <= 0:
        raise ValueError(f'Invalid height for {scan}')
    vertices = (vertices - center) / height
    with Image.open(scan_path / 'material0.jpeg') as image:
        texture = np.asarray(image.convert('RGB'))[::-1].copy()
    cameras, sources = orbit(size, layout)
    for camera in cameras:
        width, image_height = camera['WH']
        pose = np.asarray(camera['cam_from_world'])
        points = vertices @ pose[:, :3].T + pose[:, 3]
        z = points[:, 2].copy()
        if not np.isfinite(z).all() or z.min() <= 0:
            raise ValueError(f'Scan {scan} intersects the camera plane for {camera["name"]}')
        projected = (points @ np.asarray(camera['K']).T)[:, :2] / z[:, None]
        rgb, depth = rasterize(projected, z, face_uvs, faces, uv, texture, width, image_height)
        valid = np.isfinite(depth)
        if not valid.any():
            raise ValueError(f'No visible surface for {scan}/{camera["name"]}')
        depth[~valid] = 0
        name = camera['name']
        Image.fromarray(rgb).save(directory / 'images' / name, compress_level=1)
        Image.fromarray(valid.astype(np.uint8) * 255).save(directory / 'masks' / f'{name}.png', compress_level=1)
        depth_buffer = io.BytesIO()
        np.save(depth_buffer, depth, allow_pickle=False)
        (directory / 'gt_depth' / f'{name}.npy.z').write_bytes(zlib.compress(depth_buffer.getbuffer(), level=1))
    metadata = capture_metadata(scan, cameras, sources, center, height, layout)
    metadata['source_up_axis'] = source_up_axis
    staging = metadata_path.with_suffix('.tmp')
    staging.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    staging.replace(metadata_path)
    return scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('scan_list', type=Path)
    parser.add_argument('--layout', choices=ORBIT_LAYOUTS, default='compact')
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--z-up-from', type=int, help='Treat scans from this ID onward as native Z-up')
    args = parser.parse_args()
    scans = json.loads(args.scan_list.read_text(encoding='utf-8'))
    if args.size < 64 or args.size % 64 or args.workers < 1:
        parser.error('Size must be a positive multiple of 64 and workers must be positive')
    if not scans or len(set(scans)) != len(scans) or any(not scan.isascii() or not scan.isdigit() for scan in scans):
        parser.error('Scan list must contain unique numeric scan IDs')
    jobs = [(args.source, args.output, scan, args.size, args.layout,
             'z' if args.z_up_from is not None and int(scan) >= args.z_up_from else 'y') for scan in scans]
    scan = render_scan(jobs[0])
    print(f'{scan}: {args.size}px capture ready (1/{len(scans)})', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for count, scan in enumerate(workers.map(render_scan, jobs[1:]), start=2):
            print(f'{scan}: {args.size}px capture ready ({count}/{len(scans)})', flush=True)


if __name__ == '__main__':
    main()
