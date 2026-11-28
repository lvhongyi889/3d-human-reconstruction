"""Render calibrated RGB, masks and camera-Z depth with Blender's CPU ray caster."""

import argparse
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

ORBIT_LAYOUTS = {"dual": ((-4, 16), 18), "three-level": ((-20, 0, 25), 12),
                 "three-level-symmetric": ((-25, 0, 25), 12),
                 "compact": ((-4, 16), 8)}


def read_obj(path):
    vertices, uv, faces, uv_faces = [], [], [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(x) for x in fields[1:4]])
            elif fields[0] == "vt":
                uv.append([float(x) for x in fields[1:3]])
            elif fields[0] == "f":
                corners = [entry.split("/") for entry in fields[1:]]
                for index in range(1, len(corners) - 1):
                    triangle = [corners[0], corners[index], corners[index + 1]]
                    faces.append([int(corner[0]) - 1 for corner in triangle])
                    uv_faces.append([int(corner[1]) - 1 for corner in triangle])
    return np.array(vertices), np.array(uv), np.array(faces), np.array(uv_faces)


def png(path, array):
    height, width = array.shape[:2]

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 0 if array.ndim == 2 else 2, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in array)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def unit(vector):
    return vector / np.linalg.norm(vector)


def orbit(size, layout="dual"):
    width, height = 3 * size // 4, size
    focal = size * 500 / 384
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    cameras, sources = [], {}
    elevations, per_ring = ORBIT_LAYOUTS[layout]
    spacing = 360 / per_ring
    for ring, elevation in enumerate(elevations):
        tilt = np.radians(elevation)
        offset = (ring % 2) * spacing / 2
        for azimuth in range(per_ring):
            yaw_deg = spacing * azimuth + offset
            yaw = np.radians(yaw_deg)
            center = 1.85 * np.array([np.sin(yaw) * np.cos(tilt), np.sin(tilt), np.cos(yaw) * np.cos(tilt)])
            forward = unit(-center)
            right = unit(np.cross(forward, [0, 1, 0]))
            down = np.cross(forward, right)
            rotation = np.array([right, down, forward])
            index = len(cameras)
            name = f"view_{index:03d}.png"
            cameras.append(dict(image_id=index + 1, name=name, WH=[width, height], K=K.tolist(),
                                cam_from_world=np.column_stack((rotation, -rotation @ center)).tolist()))
            neighbors = [per_ring * ring + (azimuth + side) % per_ring for side in (-1, 1)]
            cross_rings = [other for other in range(len(elevations)) if abs(ring - other) == 1]
            for other in cross_rings:
                adjacent_offset = (other % 2) * spacing / 2
                if layout == "dual":
                    adjacent = [azimuth, (azimuth + 2 * ring - 1) % per_ring]
                else:
                    adjacent = sorted(range(per_ring), key=lambda i: abs((spacing * i + adjacent_offset - yaw_deg + 180) % 360 - 180))
                neighbors.extend(per_ring * other + idx for idx in adjacent[:2 // len(cross_rings)])
            sources[name] = [f"view_{neighbor:03d}.png" for neighbor in neighbors]
    return cameras, sources


def texture_colors(texture, corners, positions, texcoords):
    edge1 = corners[:, 1] - corners[:, 0]
    edge2 = corners[:, 2] - corners[:, 0]
    offset = positions - corners[:, 0]
    a = np.einsum("ij,ij->i", edge1, edge1)
    b = np.einsum("ij,ij->i", edge1, edge2)
    c = np.einsum("ij,ij->i", edge2, edge2)
    d = np.einsum("ij,ij->i", offset, edge1)
    e = np.einsum("ij,ij->i", offset, edge2)
    det = np.maximum(a * c - b * b, 1e-24)
    b1, b2 = (c * d - b * e) / det, (a * e - b * d) / det
    interpolated = texcoords[:, 0] + b1[:, None] * (texcoords[:, 1] - texcoords[:, 0]) + b2[:, None] * (texcoords[:, 2] - texcoords[:, 0])
    xy = np.clip(interpolated, 0, 1) * np.array([texture.shape[1] - 1, texture.shape[0] - 1])
    x, y = xy.astype(int).T
    x1, y1 = np.minimum(x + 1, texture.shape[1] - 1), np.minimum(y + 1, texture.shape[0] - 1)
    s, t = (xy[:, :1] - x[:, None]), (xy[:, 1:] - y[:, None])
    return (1 - t) * ((1 - s) * texture[y, x] + s * texture[y, x1]) + t * ((1 - s) * texture[y1, x] + s * texture[y1, x1])


def capture_metadata(sample, cameras, sources, center, height, layout):
    elevations, per_ring = ORBIT_LAYOUTS[layout]
    return dict(sample=sample, cameras=cameras, sources=sources, source_center=center.tolist(),
                source_height=float(height), depth_bounds=[1.20, 2.50], y_up=True,
                camera_distance_in_body_heights=1.85, raster_pixel_center=0.5, orbit_layout=layout,
                elevation_degrees=list(elevations), azimuth_views_per_layer=per_ring)


def render_sample(source, output, sample, size, layout, save_surface=True):
    import bpy
    from mathutils.bvhtree import BVHTree

    root = output / sample
    if (root / "capture.json").is_file():
        existing = json.loads((root / "capture.json").read_text(encoding="utf-8"))
        if existing.get("orbit_layout", "dual") != layout or existing["cameras"][0]["WH"] != [3 * size // 4, size]:
            raise ValueError(f"Capture layout or size has changed for {sample}; use a new output directory")
        print(f"{sample}: capture already complete", flush=True)
        return
    for path in (root / "images", root / "masks", root / "gt_depth"):
        path.mkdir(parents=True, exist_ok=True)
    vertices, uv, faces, uv_faces = read_obj(source / sample / f"{sample}.obj")
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    center = (lower + upper) / 2
    height = upper[1] - lower[1]
    vertices = (vertices - center) / height
    if save_surface:
        np.savez_compressed(root / "gt_surface.npz", vertices=vertices, faces=faces)
    tree = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
    image = bpy.data.images.load(str(source / sample / "material0.jpeg"), check_existing=False)
    tex_width, tex_height = image.size
    texture = np.empty(tex_width * tex_height * 4, dtype=np.float32)
    image.pixels.foreach_get(texture)
    texture = texture.reshape(tex_height, tex_width, 4)[..., :3].copy()
    bpy.data.images.remove(image)
    cameras, sources = orbit(size, layout)
    for camera in cameras:
        width, raster_height = camera["WH"]
        K = np.array(camera["K"])
        pose = np.array(camera["cam_from_world"])
        rotation = pose[:, :3]
        origin = -rotation.T @ pose[:, 3]
        corners_camera = vertices @ rotation.T + pose[:, 3]
        projected = corners_camera @ K.T
        projected = projected[:, :2] / projected[:, 2:3]
        minimum = np.maximum(0, np.floor(projected.min(axis=0)).astype(int))
        maximum = np.minimum([width, raster_height], np.ceil(projected.max(axis=0)).astype(int))
        hits, pixels, locations = [], [], []
        for y in range(minimum[1], maximum[1]):
            xs = np.arange(minimum[0], maximum[0])
            c_y = (y + 0.5 - K[1, 2]) / K[1, 1]
            rays = np.column_stack(((xs + 0.5 - K[0, 2]) / K[0, 0], np.full(len(xs), c_y), np.ones(len(xs)))) @ rotation
            for x, ray in zip(xs, rays.tolist()):
                point, _, face, _ = tree.ray_cast(origin, ray, 4.0)
                if face is not None:
                    hits.append(face)
                    pixels.append((y, x))
                    locations.append(point[:])
        if not hits:
            raise ValueError(f"No foreground in {sample}/{camera['name']}")
        hits, locations = np.array(hits), np.array(locations)
        ys, xs = np.array(pixels).T
        depth = np.zeros((raster_height, width), dtype=np.float32)
        depth[ys, xs] = locations @ rotation[2] + pose[2, 3]
        rgb = np.full((raster_height, width, 3), 112, dtype=np.uint8)
        colors = texture_colors(texture, vertices[faces[hits]], locations, uv[uv_faces[hits]])
        rgb[ys, xs] = np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint8)
        name = camera["name"]
        png(root / "images" / name, rgb)
        png(root / "masks" / f"{name}.png", (depth > 0).astype(np.uint8) * 255)
        np.save(root / "gt_depth" / f"{name}.npy", depth)
    metadata = capture_metadata(sample, cameras, sources, center, height, layout)
    (root / "capture.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{sample}: {len(cameras)} calibrated views rendered", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("samples", nargs="+")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--layout", choices=ORBIT_LAYOUTS, default="dual")
    parser.add_argument("--skip-surface", action="store_true", help="Write per-view targets without the mesh archive.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.size % 64:
        parser.error("--size must be a multiple of 64")
    for sample_id in args.samples:
        render_sample(args.source.resolve(), args.output.resolve(), sample_id, args.size, args.layout,
                      save_surface=not args.skip_surface)
