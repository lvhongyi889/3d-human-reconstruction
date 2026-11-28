"""Compare COLMAP PatchMatch, MVSAnywhere Hero, and PatchmatchNet on fixed views."""

import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pycolmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

EXPERIMENTS = Path(__file__).resolve().parent
CORE = EXPERIMENTS.parent
ROOT = CORE.parent
sys.path.insert(0, str(CORE))
from core import depth_map, load, read_mesh, save, sha
from hero import write_map
from point_colors import process as filter_points

BACKENDS = ("colmap", "hero", "patchmatchnet")
SUFFIX = "geometric"
PATCHMATCHNET_COMMIT = "c6d2dce962be8109779afcdb3b79880d35ff9c83"
PATCHMATCHNET = ROOT / "outputs/depth_benchmark/assets" / f"PatchmatchNet-{PATCHMATCHNET_COMMIT}"
COLMAP = ROOT / "tools/colmap/bin/colmap.exe"
TORCH_PYTHON = ROOT / ".venv/Scripts/python.exe"


def projected(projection, points):
    coordinates = points @ projection.T
    return coordinates[:, :2] / coordinates[:, 2:3], coordinates[:, 2]


def build_sparse(inputs, capture):
    """Give COLMAP fusion overlap from RGB feature tracks with fixed camera poses."""
    sparse = inputs / "sparse"
    if (inputs / "tracks.json").is_file():
        return sparse
    sparse.mkdir(exist_ok=True)
    cameras = {camera["name"]: camera for camera in capture["cameras"]}
    features, descriptions, projections = {}, {}, {}
    sift = cv2.SIFT_create(nfeatures=1800, contrastThreshold=0.01)
    for name, camera in cameras.items():
        rgb = np.asarray(Image.open(inputs / "images" / name).convert("L"))
        mask = np.asarray(Image.open(inputs / "masks" / f"{name}.png"))
        mask = cv2.erode(mask, np.ones((5, 5), dtype=np.uint8))
        keypoints, descriptors = sift.detectAndCompute(rgb, mask)
        features[name] = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float64) + 0.5
        descriptions[name] = descriptors
        projections[name] = np.array(camera["K"]) @ np.array(camera["cam_from_world"])
    pairs = sorted({tuple(sorted((name, other))) for name, neighbors in capture["sources"].items() for other in neighbors})
    matches_by_view = {name: [] for name in cameras}
    points, pair_counts = [], {}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for left, right in pairs:
        left_cam, right_cam = cameras[left], cameras[right]
        if descriptions[left] is None or descriptions[right] is None:
            continue
        candidates = matcher.knnMatch(descriptions[left], descriptions[right], k=2)
        selected = [pair[0] for pair in candidates if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
        if not selected:
            continue
        uv_left = features[left][[match.queryIdx for match in selected]]
        uv_right = features[right][[match.trainIdx for match in selected]]
        xyz = cv2.triangulatePoints(projections[left], projections[right], uv_left.T, uv_right.T).T
        with np.errstate(divide="ignore", invalid="ignore"):
            xyz /= xyz[:, 3:4]
            left_uv, left_z = projected(projections[left], xyz)
            right_uv, right_z = projected(projections[right], xyz)
        near, far = capture["depth_bounds"]
        valid = ((left_z >= near) & (left_z <= far) & (right_z >= near) & (right_z <= far)
                 & (np.linalg.norm(left_uv - uv_left, axis=1) < 0.85)
                 & (np.linalg.norm(right_uv - uv_right, axis=1) < 0.85))
        pair_counts[f"{left}/{right}"] = int(valid.sum())
        for point, a, b in zip(xyz[valid, :3], uv_left[valid], uv_right[valid]):
            point_id = len(points) + 1
            i, j = len(matches_by_view[left]), len(matches_by_view[right])
            matches_by_view[left].append(f"{a[0]} {a[1]} {point_id}")
            matches_by_view[right].append(f"{b[0]} {b[1]} {point_id}")
            points.append(f"{point_id} {' '.join(map(str, point))} 128 128 128 0 {left_cam['image_id']} {i} {right_cam['image_id']} {j}")
    for name in cameras:
        supported_neighbors = sum(count > 0 for pair, count in pair_counts.items() if name in pair.split("/"))
        if supported_neighbors < 2:
            raise RuntimeError(f"Too few RGB tracks to establish stereo fusion overlap for {name}")
    camera = next(iter(cameras.values()))
    width, height = camera["WH"]
    K = np.array(camera["K"])
    text_model = inputs / "sparse_txt"
    text_model.mkdir(exist_ok=True)
    (text_model / "cameras.txt").write_text(f"1 PINHOLE {width} {height} {K[0,0]} {K[1,1]} {K[0,2]} {K[1,2]}\n", encoding="ascii")
    image_lines = []
    for name, camera in cameras.items():
        pose = np.array(camera["cam_from_world"])
        rotation = Rotation.from_matrix(pose[:, :3]).as_quat(scalar_first=True)
        params = " ".join(map(str, np.r_[rotation, pose[:, 3]]))
        image_lines.extend([f"{camera['image_id']} {params} 1 {name}", " ".join(matches_by_view[name])])
    (text_model / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="ascii")
    (text_model / "points3D.txt").write_text("\n".join(points) + "\n", encoding="ascii")
    reconstruction = pycolmap.Reconstruction(text_model)
    if reconstruction.num_reg_images() != len(cameras) or reconstruction.num_points3D() != len(points):
        raise RuntimeError("Calibrated COLMAP model did not round-trip")
    reconstruction.write_binary(sparse)
    save(inputs / "tracks.json", dict(rgb_only=True, counts=pair_counts, points=len(points)))
    return sparse


def gpu_memory():
    query = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
    return int(query.stdout.strip()) if query.returncode == 0 and query.stdout.strip().isdigit() else None


def timed_depth(command, log):
    stop = threading.Event()
    baseline = gpu_memory()
    samples = [] if baseline is None else [baseline]

    def monitor():
        while not stop.wait(0.4):
            try:
                value = gpu_memory()
            except (OSError, subprocess.TimeoutExpired):
                continue
            if value is not None:
                samples.append(value)

    observer = threading.Thread(target=monitor, daemon=True)
    observer.start()
    start = time.monotonic()
    try:
        with log.open("wb") as stream:
            subprocess.run([str(arg) for arg in command], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                           creationflags=subprocess.CREATE_NO_WINDOW, timeout=3600, check=True)
    finally:
        stop.set()
        observer.join()
    return dict(wall_seconds=time.monotonic() - start, gpu_baseline_mib=baseline,
                gpu_peak_total_mib=max(samples) if samples else None, gpu_samples=len(samples))


def infer(backend, inputs, capture, workspace, attempt, *, hero_settings=None):
    width, height = capture["cameras"][0]["WH"]
    if backend == "colmap":
        raw = workspace / "stereo/depth_maps"
        raw.mkdir()
        (workspace / "stereo/normal_maps").mkdir()
        near, far = capture["depth_bounds"]
        command = [COLMAP, "patch_match_stereo", "--workspace_path", workspace, "--workspace_format", "COLMAP",
                   "--PatchMatchStereo.max_image_size", max(width, height), "--PatchMatchStereo.gpu_index", 0,
                   "--PatchMatchStereo.depth_min", near, "--PatchMatchStereo.depth_max", far,
                   "--PatchMatchStereo.geom_consistency", 1, "--PatchMatchStereo.filter", 1,
                   "--PatchMatchStereo.cache_size", 1, "--PatchMatchStereo.num_threads", 2]
    elif backend == "hero":
        raw = attempt / "raw_depth"
        settings = load(CORE / "config.hero.windows.local.json")["mvs"]["hero"]
        settings.update(hero_settings or {})
        settings.update(max_image_size=max(width, height))
        job = attempt / "hero_job.json"
        save(job, dict(workspace=str(workspace), masks=str(inputs / "masks"), results=str(raw), settings=settings,
                       cameras=capture["cameras"], fixed_sources=capture["sources"], threads=2))
        command = [settings["python"], CORE / "hero.py", job]
    else:
        raw = attempt / "raw_depth"
        command = [TORCH_PYTHON, EXPERIMENTS / "patchmatchnet_depth.py", PATCHMATCHNET, inputs, raw]
    timing = timed_depth(command, attempt / "depth.log")
    if backend == "hero":
        views = load(raw / "report.json")["views"].values()
        timing["model_view_seconds_median"] = float(np.median([view["seconds"] for view in views]))
        timing["torch_reserved_mib"] = max(view["torch_peak_reserved_bytes"] for view in views) / 2**20
    elif backend == "patchmatchnet":
        report = load(raw / "report.json")
        timing["model_view_seconds_median"] = float(np.median(list(report["views"].values())))
        timing["torch_reserved_mib"] = report["peak_torch_reserved_mib"]
    return raw, timing


def normals_from_depth(depth, K, valid):
    rows, cols = np.indices(depth.shape, dtype=np.float32) + 0.5
    rays = np.stack(((cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones_like(rows)), axis=-1)
    p = rays * np.where(valid, depth, 0)[..., None]

    def gradient(axis):
        forward = np.roll(p, -1, axis=axis) - p
        backward = p - np.roll(p, 1, axis=axis)
        next_ok = np.roll(valid, -1, axis=axis) & (np.abs(forward[..., 2]) < 0.03 * depth)
        prev_ok = np.roll(valid, 1, axis=axis) & (np.abs(backward[..., 2]) < 0.03 * depth)
        if axis == 0:
            next_ok[-1, :] = prev_ok[0, :] = False
        else:
            next_ok[:, -1] = prev_ok[:, 0] = False
        return np.where(next_ok[..., None], forward, 0) + np.where(prev_ok[..., None], backward, 0)

    normals = np.cross(gradient(0), gradient(1))
    lengths = np.linalg.norm(normals, axis=-1)
    active = valid & (lengths > 1e-12)
    return np.divide(normals, lengths[..., None], out=np.zeros_like(normals), where=active[..., None]), active


def stage_fusion(backend, raw, inputs, capture, workspace, attempt):
    stereo = workspace / "stereo"
    depth_dir, normal_dir = stereo / "depth_maps", stereo / "normal_maps"
    for folder in (depth_dir, normal_dir):
        folder.mkdir(exist_ok=True)
    raw_depth = attempt / "predictions"
    raw_depth.mkdir(exist_ok=True)
    for camera in capture["cameras"]:
        name = camera["name"]
        file = f"{name}.{SUFFIX}.bin"
        saved = raw_depth / f"{name}.npy"
        if saved.is_file():
            prediction = np.load(saved)
        elif backend == "colmap":
            prediction = depth_map(raw / file).copy()
        else:
            with np.load(raw / f"{name}.npz") as arrays:
                prediction = arrays["depth"]
        width, height = camera["WH"]
        if prediction.shape != (height, width):
            raise RuntimeError(f"{backend} returned a mismatched grid for {name}: {prediction.shape}")
        if not saved.is_file():
            with saved.with_suffix(".new").open("wb") as stream:
                np.save(stream, prediction)
            saved.with_suffix(".new").replace(saved)
        K = np.array(camera["K"], dtype=np.float32)
        with Image.open(inputs / "masks" / f"{name}.png") as image:
            foreground = np.array(image) > 127
        valid = foreground & (prediction > 0) & np.isfinite(prediction)
        normals, active = normals_from_depth(prediction, K, valid)
        for folder, values in ((depth_dir, np.where(active, prediction, 0)), (normal_dir, normals)):
            output = folder / file
            temporary = output.with_suffix(".new")
            temporary.unlink(missing_ok=True)
            write_map(temporary, values)
            temporary.replace(output)
    return raw_depth


def surface_samples(vertices, faces, seed, count=150_000):
    rng = np.random.default_rng(seed)
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1).astype(float)
    selected = triangles[rng.choice(len(faces), count, p=areas / areas.sum())]
    uv = rng.uniform(size=(count, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    return selected[:, 0] + uv[:, :1] * (selected[:, 1] - selected[:, 0]) + uv[:, 1:] * (selected[:, 2] - selected[:, 0])


def mesh_metrics(inputs, vertices, faces):
    with np.load(inputs / "gt_surface.npz") as target:
        reference = surface_samples(target["vertices"], target["faces"], 42)
    prediction = surface_samples(vertices, faces, 43)
    to_target = cKDTree(reference).query(prediction, workers=2)[0]
    to_prediction = cKDTree(prediction).query(reference, workers=2)[0]
    metrics = dict(mean_accuracy_h=float(to_target.mean()), mean_completion_h=float(to_prediction.mean()))
    for threshold in (0.005, 0.01):
        precision, recall = (float(np.mean(distance <= threshold)) for distance in (to_target, to_prediction))
        metrics[str(threshold)] = dict(precision=precision, recall=recall,
                                       fscore=2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return metrics


def depth_metrics(inputs, cameras, predictions):
    totals = Counter()
    for camera in cameras:
        name = camera["name"]
        target = np.load(inputs / "gt_depth" / f"{name}.npy")
        aligned = {backend: np.load(path / f"{name}.npy") for backend, path in predictions.items()}
        target_ok = target > 0
        valids = {backend: target_ok & (depth > 0) & np.isfinite(depth) for backend, depth in aligned.items()}
        common = np.logical_and.reduce(list(valids.values()))
        totals["foreground"] += int(target_ok.sum())
        totals["common"] += int(common.sum())
        for backend, depth in aligned.items():
            valid = valids[backend]
            signed = (depth[valid] - target[valid]) / target[valid]
            totals[backend, "pixels"] += int(valid.sum())
            totals[backend, "relative"] += float(np.sum(np.abs(signed), dtype=np.float64))
            totals[backend, "signed"] += float(np.sum(signed, dtype=np.float64))
            totals[backend, "within_1pct"] += int(np.count_nonzero(np.abs(signed) <= 0.01))
            totals[backend, "common_relative"] += float(np.sum(np.abs(depth[common] - target[common]) / target[common], dtype=np.float64))
    return {backend: dict(valid_fraction=totals[backend, "pixels"] / totals["foreground"],
                          abs_rel=totals[backend, "relative"] / totals[backend, "pixels"] if totals[backend, "pixels"] else None,
                          signed_relative_bias=totals[backend, "signed"] / totals[backend, "pixels"] if totals[backend, "pixels"] else None,
                          foreground_within_1pct=totals[backend, "within_1pct"] / totals["foreground"],
                          common_fraction=totals["common"] / totals["foreground"],
                          common_abs_rel=totals[backend, "common_relative"] / totals["common"] if totals["common"] else None)
            for backend in predictions}


def run_backend(backend, inputs, capture, sparse, root, *, hero_settings=None):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").is_file():
        return load(root / "result.json")
    attempts = sorted(root.glob("attempt_*"))
    reusable = [path for path in attempts if (path / "depth_timing.json").is_file()]
    attempt = reusable[-1] if reusable else root / f"attempt_{1 + len(attempts):02d}"
    workspace = attempt / "workspace"
    stereo = workspace / "stereo"
    if reusable:
        timing = load(attempt / "depth_timing.json")
        raw = stereo / "depth_maps" if backend == "colmap" else attempt / "raw_depth"
    else:
        attempt.mkdir()
        shutil.copytree(inputs / "images", workspace / "images")
        shutil.copytree(sparse, workspace / "sparse")
        stereo.mkdir()
        sources = capture["sources"]
        (stereo / "patch-match.cfg").write_text("".join(f"{name}\n{', '.join(views)}\n" for name, views in sources.items()), encoding="ascii")
        (stereo / "fusion.cfg").write_text("\n".join(sources) + "\n", encoding="ascii")
        print(f"{capture['sample']} {backend}: depth estimation", flush=True)
        raw, timing = infer(backend, inputs, capture, workspace, attempt, hero_settings=hero_settings)
        save(attempt / "depth_timing.json", timing)
    predictions = stage_fusion(backend, raw, inputs, capture, workspace, attempt)
    print(f"{capture['sample']} {backend}: fusion and Poisson", flush=True)
    # Windows native COLMAP log strings use its local code page. Relative benchmark paths are ASCII.
    local_workspace = os.path.relpath(workspace)
    options = pycolmap.StereoFusionOptions(num_threads=2, min_num_pixels=3, use_cache=True, cache_size=1,
                                         mask_path=os.path.relpath(inputs / "masks"))
    fused = attempt / "fused_raw.ply"
    start = time.monotonic()
    pycolmap.stereo_fusion(os.path.relpath(fused), local_workspace, input_type=SUFFIX, options=options, output_type="ply")
    min_points = 1000
    fusion_report = attempt / "fusion_report.json"
    fusion_report.unlink(missing_ok=True)
    try:
        filter_points(dict(pointcloud=str(fused), cameras=capture["cameras"],
                           images=str(inputs / "images"), masks=str(inputs / "masks"), depth_dir=str(stereo / "depth_maps"),
                           depth_suffix=SUFFIX, output=str(attempt), mask_interior_pixels=3, depth_relative_tolerance=0.01,
                           min_different_views=3, min_points=min_points, point_colors=dict(enabled=False)))
    except RuntimeError:
        if not fusion_report.is_file():
            raise
        fusion = load(fusion_report)
        if fusion["kept_points"] >= min_points:
            raise
        timing["fusion_and_filter_seconds"] = time.monotonic() - start
        result = dict(backend=backend, attempt=attempt.name, timing=timing, views=len(capture["cameras"]),
                      status="insufficient_fusion_support", minimum_kept_points=min_points, fusion=fusion, mesh=None)
        save(root / "result.json", result)
        print(f"{capture['sample']} {backend}: fusion retained {fusion['kept_points']}/{min_points} required points", flush=True)
        return result
    timing["fusion_and_filter_seconds"] = time.monotonic() - start
    mesh = attempt / "mesh.ply"
    start = time.monotonic()
    pycolmap.poisson_meshing(os.path.relpath(attempt / "points.ply"), os.path.relpath(mesh),
                           options=pycolmap.PoissonMeshingOptions(depth=10, trim=0, color=False, num_threads=2))
    timing["poisson_seconds"] = time.monotonic() - start
    vertices, faces = read_mesh(mesh)
    result = dict(backend=backend, attempt=attempt.name, timing=timing, mesh_sha256=sha(mesh),
                  views=len(capture["cameras"]), mesh_vertices=len(vertices), mesh_triangles=len(faces),
                  fusion=load(attempt / "fusion_report.json"), mesh=mesh_metrics(inputs, vertices, faces))
    save(root / "result.json", result)
    print(f"{capture['sample']} {backend}: {len(faces):,} triangles", flush=True)
    return result


def summarize(root, samples):
    comparison = [load(root / "runs" / sample / "comparison.json") for sample in samples]
    counts = {entry["sample"]: len(entry["results"]) for entry in comparison}
    if any(count != len(BACKENDS) for count in counts.values()):
        raise RuntimeError(f"Full comparison requires all three backends: {counts}")
    means = {}
    for backend in BACKENDS:
        rows = [entry["results"][backend] for entry in comparison]
        common_errors = [row["depth"]["common_abs_rel"] for row in rows if row["depth"]["common_abs_rel"] is not None]
        means[backend] = dict(
            coverage=float(np.mean([row["depth"]["valid_fraction"] for row in rows])),
            common_abs_rel=float(np.mean(common_errors)) if common_errors else None,
            fscore_0_005h=float(np.mean([row["mesh"]["0.005"]["fscore"] for row in rows if row["mesh"]])) if any(row["mesh"] for row in rows) else None,
            fscore_0_01h=float(np.mean([row["mesh"]["0.01"]["fscore"] for row in rows if row["mesh"]])) if any(row["mesh"] for row in rows) else None,
            mesh_successes=sum(row["mesh"] is not None for row in rows),
            mean_depth_wall_seconds=float(np.mean([row["timing"]["wall_seconds"] for row in rows])),
        )
    capture = load(root / "inputs" / samples[0] / "capture.json")
    for entry in comparison:
        sample = entry["sample"]
        for backend, result in entry["results"].items():
            if result["mesh"] is None:
                continue
            mesh = Path("runs") / sample / backend / result["attempt"] / "mesh.ply"
            if sha(root / mesh) != result["mesh_sha256"]:
                raise RuntimeError(f"Mesh hash changed: {mesh}")
            result["mesh_file"] = mesh.as_posix()
    settings = dict(width_height=capture["cameras"][0]["WH"], views=len(capture["cameras"]), sources_per_reference=4,
                    coordinate_unit="normalized scan bounding-box height", known_rendered_cameras=True,
                    sparse_tracks="RGB SIFT triangulation with fixed poses", colmap_geometric_consistency=True,
                    mesh_surface_samples=150000, mesh_alignment="shared native experiment frame; no fitting",
                    fusion_min_pixels=3, point_filter_min_views=3, poisson_depth=10,
                    patchmatchnet_commit=PATCHMATCHNET_COMMIT, hero_commit="5bd49bba0992aa56060e1aa3bb40b2150b04726f")
    if "orbit_layout" in capture:
        settings.update(orbit_layout=capture["orbit_layout"], elevation_degrees=capture["elevation_degrees"],
                        azimuth_views_per_layer=capture["azimuth_views_per_layer"])
    save(root / "summary.json", dict(settings=settings, sample_means=means, comparisons=comparison))
    save_error_panel(root, comparison)


def save_error_panel(root, comparison, *, views_by_sample=None, output_name="depth_error_panel.png"):
    tile_width, tile_height = 160, 214
    step_x, step_y = 172, 246
    left, top = 30, 113
    chart = Image.new("RGB", (left * 2 + 4 * step_x - 12, top + len(comparison) * step_y + 54), "#f5f6f2")
    draw = ImageDraw.Draw(chart)
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    bold_path = Path("C:/Windows/Fonts/segoeuib.ttf")
    small = ImageFont.truetype(str(font_path), 14) if font_path.is_file() else ImageFont.load_default()
    heading = ImageFont.truetype(str(bold_path), 18) if bold_path.is_file() else small
    title = ImageFont.truetype(str(bold_path), 28) if bold_path.is_file() else heading
    draw.text((left, 22), "THuman2.1 depth error", fill="#13242c", font=title)
    description = ("Worst Hero view on the high orbit. Same camera across all three backends."
                   if views_by_sample else "One fixed camera per subject. Relative error on the rendered foreground.")
    draw.text((left, 58), description, fill="#40535d", font=small)
    names = ("Input RGB", "COLMAP PatchMatch", "MVSAnywhere Hero", "PatchmatchNet")
    for i, name in enumerate(names):
        draw.text((left + i * step_x, 89), name, fill="#24363e", font=small)
    anchors = np.array([[20, 87, 99], [55, 171, 159], [246, 216, 105], [201, 58, 51]], dtype=float)

    def color(values):
        return np.stack([np.interp(values, [0, 1.5, 3, 5], anchors[:, channel]) for channel in range(3)], axis=-1).astype(np.uint8)

    for row, entry in enumerate(comparison):
        sample = entry["sample"]
        y = top + row * step_y
        inputs = root / "inputs" / sample
        name = views_by_sample[sample] if views_by_sample else "view_000.png"
        target = np.load(inputs / "gt_depth" / f"{name}.npy")
        with Image.open(inputs / "images" / name) as im:
            chart.paste(im.resize((tile_width, tile_height), Image.Resampling.LANCZOS), (left, y))
        draw.text((left, y + tile_height + 4), f"{sample}  {name[5:8]}" if views_by_sample else sample,
                  fill="#24363e", font=heading)
        for col, backend in enumerate(BACKENDS, 1):
            result = entry["results"][backend]
            path = root / "runs" / sample / backend / result["attempt"] / "predictions" / f"{name}.npy"
            prediction = np.load(path)
            foreground = target > 0
            valid = foreground & (prediction > 0) & np.isfinite(prediction)
            values = np.full((*target.shape, 3), [226, 229, 228], dtype=np.uint8)
            values[foreground & ~valid] = [119, 78, 150]
            values[valid] = color(100 * np.abs(prediction[valid] - target[valid]) / target[valid])
            x = left + col * step_x
            chart.paste(Image.fromarray(values).resize((tile_width, tile_height), Image.Resampling.NEAREST), (x, y))
            mesh = result["mesh"]
            rating = f"Mesh F@1%H {100 * mesh['0.01']['fscore']:.1f}%" if mesh else "Fusion support too low"
            draw.text((x, y + tile_height + 6), rating,
                      fill="#24363e", font=small)
    y = top + len(comparison) * step_y + 6
    draw.rectangle((left, y, left + 13, y + 13), fill=(119, 78, 150))
    draw.text((left + 20, y - 3), "Missing depth", fill="#40535d", font=small)
    strip = color(np.linspace(0, 5, 180))
    chart.paste(Image.fromarray(np.repeat(strip[None], 12, axis=0)), (left + 150, y))
    draw.text((left + 150, y + 14), "0%", fill="#40535d", font=small)
    draw.text((left + 305, y + 14), "5%+", fill="#40535d", font=small)
    chart.save(root / output_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("samples", nargs="+")
    parser.add_argument("--backend", choices=BACKENDS, action="append")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    root = args.root.resolve()
    if args.summarize_only:
        summarize(root, args.samples)
        return
    failures = []
    for sample in args.samples:
        inputs = root / "inputs" / sample
        capture = load(inputs / "capture.json")
        sparse = build_sparse(inputs, capture)
        sample_output = root / "runs" / sample
        for backend in args.backend or BACKENDS:
            try:
                run_backend(backend, inputs, capture, sparse, sample_output / backend)
            except Exception as exc:
                failures.append((sample, backend))
                print(f"{sample} {backend}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
        results = {backend: load(sample_output / backend / "result.json") for backend in BACKENDS
                   if (sample_output / backend / "result.json").is_file()}
        if results:
            predictions = {backend: sample_output / backend / result["attempt"] / "predictions" for backend, result in results.items()}
            per_backend_depth = depth_metrics(inputs, capture["cameras"], predictions)
            for backend, result in results.items():
                result["depth"] = per_backend_depth[backend]
            save(sample_output / "comparison.json", dict(sample=sample, results=results))
    if failures:
        raise SystemExit(f"Failed combinations: {failures}")
    if args.backend is None:
        summarize(root, args.samples)


if __name__ == "__main__":
    main()
