"""Summarize paired resolution and orbit tests on THuman captures."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from benchmark_depth import BACKENDS, load, save, sha


CASES = {
    ("dual", 384): "384x288",
    ("dual", 1024): "factorial/dual_1024",
    ("three-level", 384): "factorial/three_384",
    ("three-level", 1024): "1k_three_level",
}

METRICS = {
    "mesh_f005": ("mesh", "0.005", "fscore"),
    "mesh_f01": ("mesh", "0.01", "fscore"),
    "mesh_precision_f01": ("mesh", "0.01", "precision"),
    "mesh_recall_f01": ("mesh", "0.01", "recall"),
    "foreground_depth_within_1pct": ("depth", "foreground_within_1pct"),
    "foreground_depth_coverage": ("depth", "valid_fraction"),
    "shared_foreground_absrel": ("depth", "common_abs_rel"),
    "depth_seconds": ("timing", "wall_seconds"),
    "device_peak_mib": ("timing", "gpu_peak_total_mib"),
}


def digest(row):
    values = {}
    for metric, path in METRICS.items():
        value = row
        for key in path:
            value = value.get(key) if value is not None else None
        values[metric] = value
    return values


def check_pair(captures, layout):
    low, high = (captures[layout, resolution] for resolution in (384, 1024))
    if low["sources"] != high["sources"]:
        raise RuntimeError(f"Source views change with resolution for {layout}")
    for left, right in zip(low["cameras"], high["cameras"], strict=True):
        if left["name"] != right["name"]:
            raise RuntimeError(f"Reference views change with resolution for {layout}")
        np.testing.assert_allclose(left["cam_from_world"], right["cam_from_world"], atol=1e-10)
        np.testing.assert_allclose(np.asarray(left["K"]) / [[384], [384], [1]],
                                   np.asarray(right["K"]) / [[1024], [1024], [1]], atol=1e-10)


def hero_orbit_failures(inputs, predictions, capture, layout):
    angles = capture.get("elevation_degrees", [-4, 16] if layout == "dual" else [-20, 0, 25])
    cameras = capture["cameras"]
    views_per_layer = len(cameras) // len(angles)
    layers = {}
    for index, elevation in enumerate(angles):
        errors = []
        for camera in cameras[index * views_per_layer:(index + 1) * views_per_layer]:
            name = f"{camera['name']}.npy"
            depth = np.load(inputs / "gt_depth" / name)
            candidate = np.load(predictions / name)
            valid = (depth > 0) & np.isfinite(candidate) & (candidate > 0)
            if valid.any():
                errors.append(float(np.mean(np.abs(candidate[valid] / depth[valid] - 1))))
        layers[str(elevation)] = dict(views=views_per_layer, assessed_views=len(errors),
                                      median_view_absrel=float(np.median(errors)) if errors else None,
                                      views_absrel_gt_100pct=sum(error > 1 for error in errors))
    return layers


def analyze(root, samples):
    subjects, artifacts = {}, {}
    for sample in samples:
        captures, edges, rows = {}, {}, {}
        for key, directory in CASES.items():
            layout, resolution = key
            case = root / directory
            inputs = case / "inputs" / sample
            captures[key] = load(inputs / "capture.json")
            graph = load(inputs / "tracks.json")["counts"]
            edges[key] = {pair for pair, count in graph.items() if count > 0}
            comparison = load(case / "runs" / sample / "comparison.json")["results"]
            if set(comparison) != set(BACKENDS):
                raise RuntimeError(f"Missing a backend for {sample}/{directory}")
            rows[key] = {backend: digest(result) for backend, result in comparison.items()}
            for backend, result in comparison.items():
                attempt = case / "runs" / sample / backend / result["attempt"]
                mesh = attempt / "mesh.ply"
                if len(list((attempt / "predictions").glob("*.npy"))) != 36:
                    raise RuntimeError(f"Depth map count mismatch for {case}/{sample}/{backend}")
                if backend == "hero":
                    rows[key][backend]["layer_depth"] = hero_orbit_failures(inputs, attempt / "predictions", captures[key], layout)
                if result["mesh"] is None:
                    rows[key][backend]["status"] = result["status"]
                    rows[key][backend]["fusion_kept_points"] = result["fusion"]["kept_points"]
                    continue
                if sha(mesh) != result["mesh_sha256"]:
                    raise RuntimeError(f"Mesh hash mismatch for {mesh}")
                if directory.startswith("factorial/"):
                    artifacts[f"meshes/{layout}_{resolution}/{sample}/{backend}.ply"] = mesh
        edge_changes = {}
        for layout in ("dual", "three-level"):
            check_pair(captures, layout)
            edge_changes[layout] = sorted(edges[layout, 384] ^ edges[layout, 1024])
        contrasts = {}

        def difference(before, after):
            return None if before is None or after is None else (after - before) * 100

        for backend in BACKENDS:
            dual_small, dual_large, three_small, three_large = (rows[key][backend]["mesh_f01"] for key in CASES)
            contrasts[backend] = dict(
                resolution_gain_dual=difference(dual_small, dual_large),
                resolution_gain_three_layer=difference(three_small, three_large),
                three_layer_gain_384=difference(dual_small, three_small),
                three_layer_gain_1024=difference(dual_large, three_large),
            )
        subjects[sample] = dict(cells={f"{layout}_{size}": value for (layout, size), value in rows.items()},
                                resolution_changed_sparse_overlap_pairs=edge_changes,
                                mesh_f01_differences_in_percentage_points=contrasts)
    means = {f"{layout}_{size}": {backend: {} for backend in BACKENDS} for layout, size in CASES}
    for cell, rows in means.items():
        for backend, metrics in rows.items():
            for metric in METRICS:
                values = [subject["cells"][cell][backend][metric] for subject in subjects.values()]
                present = [value for value in values if value is not None]
                metrics[metric] = float(np.mean(present)) if present else None
            metrics["mesh_successes"] = sum(subject["cells"][cell][backend]["mesh_f01"] is not None for subject in subjects.values())
    return dict(subjects=subjects, sample_means=means, mesh_distance_unit="scan bounding-box height",
                orbit_design_note="Elevation coverage and per-layer azimuth spacing differ between the two layouts"), artifacts


def deliver(root, samples):
    report, artifacts = analyze(root, samples)
    output = root / "factorial"
    save(output / "summary.json", report)
    artifacts["summary.json"] = output / "summary.json"
    hero_path = output / "hero_source_study/summary.json"
    if hero_path.is_file():
        study = load(hero_path)
        artifacts["hero_source_study/summary.json"] = hero_path
        for row in study["comparisons"]:
            sample = row["sample"]
            candidate = row["candidate"]
            if candidate["mesh"] is not None:
                mesh = hero_path.parent / sample / "hero" / candidate["attempt"] / "mesh.ply"
                if sha(mesh) != candidate["mesh_sha256"]:
                    raise RuntimeError(f"Unexpected revised Hero mesh content for {sample}")
                artifacts[f"hero_source_study/{sample}/mesh.ply"] = mesh
            artifacts[f"hero_source_study/{sample}/sources.json"] = hero_path.parent / sample / "sources.json"
    preview = output / "geometry_comparison.png"
    if preview.is_file():
        artifacts[preview.name] = preview
    archive_path = output / "meshes_and_metrics.zip"
    with ZipFile(archive_path, "w", ZIP_DEFLATED, compresslevel=5) as archive:
        for key, path in artifacts.items():
            archive.write(path, key)
    with ZipFile(archive_path) as archive:
        if set(archive.namelist()) != set(artifacts) or archive.testzip() is not None:
            raise RuntimeError("The ZIP package failed verification")
    print(f"Verified {sum(name.endswith('.ply') for name in artifacts)} new meshes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_root", type=Path)
    parser.add_argument("samples", nargs="+", choices=("0000", "0013", "0018"))
    args = parser.parse_args()
    deliver(args.benchmark_root, args.samples)
