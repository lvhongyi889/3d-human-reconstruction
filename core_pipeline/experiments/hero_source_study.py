"""Retest Hero's upper-ring references using RGB matches and fixed camera poses."""

import argparse
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from benchmark_depth import CORE, depth_metrics, load, run_backend, save, timed_depth


def match_features(inputs, cameras):
    detector = cv2.SIFT_create(nfeatures=1800, contrastThreshold=0.01)
    features = {}
    for camera in cameras:
        name = camera["name"]
        width, height = camera["WH"]
        size = (width // 2, height // 2)
        with Image.open(inputs / "images" / name) as image:
            gray = cv2.resize(np.asarray(image.convert("L")), size, interpolation=cv2.INTER_AREA)
        with Image.open(inputs / "masks" / f"{name}.png") as image:
            mask = cv2.resize(np.asarray(image), size, interpolation=cv2.INTER_NEAREST)
        points, descriptors = detector.detectAndCompute(gray, cv2.erode(mask, np.ones((3, 3), dtype=np.uint8)))
        K = np.asarray(camera["K"]).copy()
        K[:2] *= 0.5
        K[:2, 2] -= 0.5
        pose = np.asarray(camera["cam_from_world"])
        features[name] = (np.asarray([(*point.pt, 1) for point in points]), descriptors, K, pose)
    return features


def inliers(matcher, first, second):
    points_ref, desc_ref, K_ref, pose_ref = first
    points_src, desc_src, K_src, pose_src = second
    if desc_ref is None or desc_src is None:
        return 0
    pairs = matcher.knnMatch(desc_ref, desc_src, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
    if not good:
        return 0
    R = pose_src[:, :3] @ pose_ref[:, :3].T
    x, y, z = pose_src[:, 3] - R @ pose_ref[:, 3]
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    F = np.linalg.inv(K_src).T @ skew @ R @ np.linalg.inv(K_ref)
    ref = points_ref[[match.queryIdx for match in good]]
    src = points_src[[match.trainIdx for match in good]]
    line_src, line_ref = ref @ F.T, src @ F
    residual = np.abs(np.einsum("ij,ij->i", src, line_src))
    denominator = np.sqrt((line_src[:, :2] ** 2 + line_ref[:, :2] ** 2).sum(1))
    return int((residual < 1.25 * denominator).sum())


def study_sources(inputs, capture):
    cameras = capture["cameras"]
    names = [camera["name"] for camera in cameras]
    per_ring = capture["azimuth_views_per_layer"]
    upper = names[-per_ring:]
    upper_names = set(upper)
    features = match_features(inputs, cameras)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    # Each camera looks at the common origin. The cosine of its viewing angle is the dot product of optical axes.
    axes = {name: features[name][3][2, :3] for name in names}
    result = dict(capture["sources"])
    details = {}
    for ref in upper:
        candidates = []
        for src in names:
            angle = float(np.degrees(np.arccos(np.clip(axes[ref] @ axes[src], -1, 1))))
            if 20 <= angle <= 60:
                count = inliers(matcher, features[ref], features[src])
                score = count * np.exp(-0.5 * ((angle - 30) / 17) ** 2)
                candidates.append(dict(source=src, foreground_matches=count, angle_deg=angle, score=float(score)))
        candidates.sort(key=lambda item: (-item["score"], item["source"]))
        supported = [item["source"] for item in candidates if item["foreground_matches"] >= 5]
        lower_sources = [name for name in supported if name not in upper_names][:3]
        upper_sources = [name for name in supported if name in upper_names][:1]
        chosen = lower_sources + upper_sources if len(lower_sources) == 3 and len(upper_sources) == 1 else []
        before = capture["sources"][ref]
        if len(chosen) == 4 and set(chosen) != set(before):
            result[ref] = chosen
        details[ref] = dict(before=before, after=result[ref], candidates=candidates)
    return result, details, upper


def assess(inputs, capture, top, before, after):
    common = {"baseline": before, "covisibility": after}
    cameras = capture["cameras"]
    high_cameras = [camera for camera in cameras if camera["name"] in top]
    per_view = {camera["name"]: depth_metrics(inputs, [camera], common) for camera in high_cameras}
    failures = {method: [name for name, row in per_view.items() if row[method]["abs_rel"] > 1] for method in common}
    return dict(all_depth=depth_metrics(inputs, cameras, common), high_depth=depth_metrics(inputs, high_cameras, common),
                high_failed_views_absrel_gt_100pct=failures, high_per_view=per_view)


def run(sample, baseline, output):
    inputs = baseline / "inputs" / sample
    candidate_root = output / sample
    if (candidate_root / "comparison.json").is_file():
        return load(candidate_root / "comparison.json")
    capture = load(inputs / "capture.json")
    if capture["elevation_degrees"][-1] != 25 or capture["cameras"][0]["WH"] != [768, 1024]:
        raise ValueError("Expected the 1K three-layer benchmark capture")
    baseline_root = baseline / "runs" / sample / "hero"
    baseline_result = load(baseline_root / "result.json")
    baseline_attempt = baseline_root / baseline_result["attempt"]
    baseline_depth = baseline_attempt / "predictions"
    sources, choices, high = study_sources(inputs, capture)
    changed = [name for name in high if capture["sources"][name] != sources[name]]
    save(candidate_root / "sources.json", dict(changed=changed, angle_range_deg=[20, 60],
                                               min_foreground_sift_matches=5,
                                               sources_from_lower_layers=3, sources_from_upper_layer=1, views=choices))
    if not changed:
        raise RuntimeError(f"{sample}: source selector proposed the baseline for every view")
    backend = candidate_root / "hero"
    cached = sorted(path for path in backend.glob("attempt_*") if (path / "depth_timing.json").is_file())
    if not cached:
        attempt = backend / f"attempt_{1 + len(list(backend.glob('attempt_*'))):02d}"
        workspace = attempt / "workspace"
        shutil.copytree(inputs / "images", workspace / "images")
        shutil.copytree(baseline_attempt / "workspace/sparse", workspace / "sparse")
        raw = attempt / "raw_depth"
        settings = load(CORE / "config.hero.windows.local.json")["mvs"]["hero"]
        settings["max_image_size"] = 1024
        job = attempt / "hero_job.json"
        save(job, dict(workspace=str(workspace), masks=str(inputs / "masks"), results=str(raw), settings=settings,
                       cameras=capture["cameras"], fixed_sources=sources, reference_images=changed, threads=2))
        timing = timed_depth([settings["python"], CORE / "hero.py", job], attempt / "depth.log")
        report = load(raw / "report.json")["views"]
        if set(report) != set(changed) or any(set(row["sources"]) != set(sources[name]) for name, row in report.items()):
            raise RuntimeError("Hero used unexpected camera views")
        print(f"{sample}: inferred {len(changed)} changed high-ring views", flush=True)
        shutil.copyfile(baseline_attempt / "workspace/stereo/fusion.cfg", workspace / "stereo/fusion.cfg")
        predictions = attempt / "predictions"
        predictions.mkdir()
        for name in sources:
            file = f"{name}.npy"
            if name in changed:
                with np.load(raw / f"{name}.npz") as arrays:
                    np.save(predictions / file, arrays["depth"])
            else:
                shutil.copyfile(baseline_depth / file, predictions / file)
        timing["reference_images_run"] = len(changed)
        save(attempt / "depth_timing.json", timing)
    candidate = run_backend("hero", inputs, capture, inputs / "sparse", backend)
    result = dict(sample=sample, changed_views=changed, baseline_mesh=baseline_result["mesh"], candidate=candidate)
    result.update(assess(inputs, capture, high, baseline_depth, backend / candidate["attempt"] / "predictions"))
    save(candidate_root / "comparison.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("samples", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    comparisons = [run(sample, args.baseline.resolve(), args.output.resolve()) for sample in args.samples]
    save(args.output / "summary.json", dict(comparisons=comparisons))
