"""Preview the delivered OBJ materials from two fixed angles for each textured mesh."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factorial_mesh_preview import read_mesh


LAYOUTS = {"dual": "Two-layer orbit", "three_level": "Three-layer orbit"}
METHODS = {"COLMAP_PatchMatch": "COLMAP PatchMatch",
           "MVSAnywhere_Hero_Silhouette": "MVSAnywhere Hero (silhouette)", "PatchmatchNet": "PatchmatchNet"}
SAMPLES = ("0000", "0013", "0018")
WIDTH, HEIGHT = 138, 186


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def render_views(folder):
    import bpy
    from mathutils.bvhtree import BVHTree

    model = folder / "model"
    coordinates, faces = read_mesh(Path(read_json(folder / "job.json")["mesh"]))
    cameras = read_json(model / "cameras.json")
    assignment = np.full(len(faces), -1, dtype=np.int32)
    with np.load(model / "face_provenance.npz") as provenance:
        assignment[provenance["raw_poisson_face_index"]] = provenance["texture_view_index"]
    bvh = BVHTree.FromPolygons(coordinates.tolist(), faces.tolist(), all_triangles=True)
    images = np.full((2, HEIGHT, WIDTH, 3), [230, 235, 239], dtype=np.uint8)
    hits, views, spots = [], [], []
    for side, direction in enumerate((1, -1)):
        for row in range(HEIGHT):
            y = (0.5 * HEIGHT - row - 0.5) * (1.14 / HEIGHT)
            for col in range(WIDTH):
                x = direction * (col + 0.5 - 0.5 * WIDTH) * (1.14 / HEIGHT)
                point, _, face, _ = bvh.ray_cast((x, y, direction * 2), (0, 0, -direction), 4)
                if face is None:
                    continue
                images[side, row, col] = [128, 128, 128]
                if assignment[face] >= 0:
                    hits.append(point[:])
                    views.append(assignment[face])
                    spots.append((side, row, col))
    points, views, spots = np.asarray(hits), np.asarray(views), np.asarray(spots)
    for view in np.unique(views):
        select = views == view
        camera = cameras[view]
        pose, K = np.asarray(camera["cam_from_world"]), np.asarray(camera["K"])
        xyz = points[select] @ pose[:, :3].T + pose[:, 3]
        uv = (xyz @ K.T)[:, :2] / xyz[:, 2:3] / camera["WH"]
        image = bpy.data.images.load(str(model / "textures" / f"view_{view:05d}.png"), check_existing=False)
        width, height = image.size
        buffer = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(buffer)
        bpy.data.images.remove(image)
        pixels = buffer.reshape(height, width, 4)[..., :3]
        x = np.clip(np.floor(uv[:, 0] * width).astype(int), 0, width - 1)
        y = height - 1 - np.clip(np.floor(uv[:, 1] * height).astype(int), 0, height - 1)
        images[tuple(spots[select].T)] = np.rint(np.clip(pixels[y, x], 0, 1) * 255).astype(np.uint8)
    return images


def completed_targets(output):
    for layout in LAYOUTS:
        for sample in SAMPLES:
            for method in METHODS:
                yield layout, sample, method, output / layout / sample / method / "textured"


def render(output):
    target = output / "preview_tiles"
    target.mkdir(exist_ok=True)
    for layout, sample, method, folder in completed_targets(output):
        name = target / f"{layout}_{sample}_{method}.npz"
        if name.is_file():
            continue
        np.savez_compressed(name, images=render_views(folder))
        print(f"Previewed {layout}/{sample}/{method}", flush=True)


def compose(output):
    from PIL import Image, ImageDraw, ImageFont

    tile_root = output / "preview_tiles"
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 30)
    bold = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 18)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 15)
    ink = "#21343f"
    for layout, description in LAYOUTS.items():
        sheet = Image.new("RGB", (982, 805), "#f6f7f6")
        draw = ImageDraw.Draw(sheet)
        draw.text((24, 20), f"1K textured meshes · {description}", fill=ink, font=title)
        draw.text((24, 59), "Two fixed opposing views. Untextured faces are shown in gray.", fill=ink, font=font)
        for col, (method, label) in enumerate(METHODS.items()):
            x = 54 + 306 * col
            draw.text((x, 98), label, fill=ink, font=bold)
            for row, sample in enumerate(SAMPLES):
                y = 131 + row * 219
                draw.text((x, y), sample, fill=ink, font=bold)
                with np.load(tile_root / f"{layout}_{sample}_{method}.npz") as tiles:
                    for side, tile in enumerate(tiles["images"]):
                        sheet.paste(Image.fromarray(tile), (x + side * (WIDTH + 5), y + 25))
        sheet.save(output / f"1k_{layout}_texture_preview.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    if "--" in sys.argv:
        render(parser.parse_args(sys.argv[sys.argv.index("--") + 1:]).output.resolve())
    else:
        compose(parser.parse_args().output.resolve())
