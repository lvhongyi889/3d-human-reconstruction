"""Render the 0000 Mesh comparison from fixed front and oblique viewpoints."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


CASES = (("Two layers / 384", "384x288"), ("Two layers / 1K", "factorial/dual_1024"),
         ("Three layers / 384", "factorial/three_384"), ("Three layers / 1K", "1k_three_level"))
BACKENDS = (("COLMAP PatchMatch", "colmap"), ("MVSAnywhere Hero", "hero"), ("PatchmatchNet", "patchmatchnet"))
SHOTS = ("front", "upper", "feet")


def read_mesh(path):
    with path.open("rb") as stream:
        header = []
        for line in stream:
            text = line.decode("ascii").strip()
            header.append(text)
            if text == "end_header":
                break
        if header[1] != "format binary_little_endian 1.0":
            raise ValueError(f"Expected binary little-endian PLY: {path}")
        at = next(i for i, line in enumerate(header) if line.startswith("element vertex "))
        face = next(i for i, line in enumerate(header) if line.startswith("element face "))
        if header[at + 1:face] != ["property float x", "property float y", "property float z",
                                  "property uchar red", "property uchar green", "property uchar blue"] or \
                header[face + 1:-1] != ["property list int int vertex_indices"]:
            raise ValueError(f"Expected PyCOLMAP Poisson vertex and face layout: {path}")
        vertices = np.fromfile(stream, dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))], count=int(header[at].split()[-1]))["xyz"]
        faces = np.fromfile(stream, dtype="<i4", count=4 * int(header[face].split()[-1])).reshape(-1, 4)
        if not np.all(faces[:, 0] == 3):
            raise ValueError(f"Expected triangles: {path}")
    return vertices, faces[:, 1:]


def render(vertices, faces):
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
    plates = {}
    for name, yaw, tilt, target_y, width, height, span in (
        ("front", 0, 4, 0, 190, 245, 1.13),
        ("upper", 28, 6, 0.29, 190, 118, 0.50),
        ("feet", 20, -10, -0.40, 190, 91, 0.30),
    ):
        yaw, tilt = np.radians((yaw, tilt))
        outward = np.array([np.sin(yaw) * np.cos(tilt), np.sin(tilt), np.cos(yaw) * np.cos(tilt)])
        right = np.cross([0, 1, 0], outward)
        right /= np.linalg.norm(right)
        up = np.cross(outward, right)
        center = 2 * outward + [0, target_y, 0]
        light = 0.55 * up - 0.35 * right + 0.76 * outward
        light /= np.linalg.norm(light)
        direction = (-outward).tolist()
        plate = np.full((height, width, 3), [238, 241, 243], dtype=np.uint8)
        columns = np.arange(width) + 0.5 - width / 2
        for row in range(height):
            origins = center + (columns[:, None] * right + (height / 2 - row - 0.5) * up) * span / height
            for col, origin in enumerate(origins.tolist()):
                hit, normal, _, _ = tree.ray_cast(origin, direction, 4)
                if hit is None:
                    continue
                vector = np.array(normal)
                if vector @ outward < 0:
                    vector = -vector
                intensity = 0.32 + 0.68 * max(0, float(vector @ light))
                plate[row, col] = np.array([171, 186, 203]) * intensity
        plates[name] = plate
    return plates


def render_tiles(root, sample):
    output = root / "factorial/preview_tiles"
    output.mkdir(parents=True, exist_ok=True)
    with np.load(root / "384x288/inputs" / sample / "gt_surface.npz") as gt:
        np.savez_compressed(output / "reference.npz", **render(gt["vertices"], gt["faces"]))
    for i, (_, case) in enumerate(CASES):
        for _, backend in BACKENDS:
            run = root / case / "runs" / sample / backend
            result = json.loads((run / "result.json").read_text(encoding="utf-8-sig"))
            if result["mesh"] is None:
                np.savez_compressed(output / f"{i}_{backend}.npz", fusion_kept_points=result["fusion"]["kept_points"])
                continue
            mesh = run / result["attempt"] / "mesh.ply"
            np.savez_compressed(output / f"{i}_{backend}.npz", **render(*read_mesh(mesh)))
            print(f"Rendered {sample} {case} {backend}", flush=True)


def compose(root, sample):
    from PIL import Image, ImageDraw, ImageFont

    output = root / "factorial"
    tiles = output / "preview_tiles"
    canvas = Image.new("RGB", (1080, 1618), "#f5f6f5")
    txt = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
    bold = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 18)
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 30)
    txt.text((28, 20), f"THuman2.1 {sample} mesh comparison", font=title, fill="#21303c")
    txt.text((28, 61), "Fixed front view, with oblique details of the head and raised hand above the feet.", font=font, fill="#405260")
    labels = (*[label for label, _ in CASES], "Reference scan")
    for i, label in enumerate(labels):
        txt.text((28 + 206 * i, 104), label, font=bold, fill="#21303c")
    for row, (label, backend) in enumerate(BACKENDS):
        top = 137 + 486 * row
        txt.text((28, top), label, font=bold, fill="#21303c")
        for col, path in enumerate([tiles / f"{i}_{backend}.npz" for i in range(len(CASES))] + [tiles / "reference.npz"]):
            y = top + 27
            with np.load(path) as views:
                if "fusion_kept_points" in views:
                    x = 28 + 206 * col
                    txt.rectangle((x, y, x + 190, y + 245), fill="#e5e8eb")
                    txt.text((x + 13, y + 96), "Fusion support too low", font=font, fill="#405260")
                    txt.text((x + 13, y + 121), f"{views['fusion_kept_points']} of 1,000 points", font=font, fill="#405260")
                    continue
                for shot in SHOTS:
                    image = Image.fromarray(views[shot])
                    canvas.paste(image, (28 + 206 * col, y))
                    y += image.height + 3
    canvas.save(output / "geometry_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sample")
    if "--" in sys.argv:
        args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
        render_tiles(args.root.resolve(), args.sample)
    else:
        args = parser.parse_args()
        compose(args.root.resolve(), args.sample)
