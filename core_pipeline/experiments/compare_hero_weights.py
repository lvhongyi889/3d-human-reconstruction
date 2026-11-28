"""Compare fine-tuned Hero outputs with the cached 1K four-method benchmark."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmark_depth import depth_metrics, load, save, sha


SAMPLES = ("0000", "0013", "0018")
LAYOUTS = {"three_level": "1k_three_level", "dual": "factorial/dual_1024"}
METHODS = {"colmap": "COLMAP PatchMatch", "hero": "Official Hero", "hero_finetuned": "Fine-tuned Hero",
           "patchmatchnet": "PatchmatchNet"}


def figures(path, rows, methods=METHODS, reference_label="official Hero"):
    canvas = Image.new("RGB", (1010, 911), "#f3f5f4")
    ink = "#1b2c36"
    text = ImageDraw.Draw(canvas)
    regular = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 15)
    bold = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 20)
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 28)
    text.text((28, 18), "1K high-orbit depth comparison", font=title, fill=ink)
    text.text((28, 57), f"For each scan, the +25° view with the highest {reference_label} error. Same view across methods.",
              font=regular, fill=ink)
    columns = [28 + 194 * i for i in range(5)]
    for x, label in zip(columns, ["Input RGB", *methods.values()], strict=True):
        text.text((x, 88), label, font=regular, fill=ink)
    anchors = np.array([[20, 87, 99], [55, 171, 159], [246, 216, 105], [201, 58, 51]], dtype=float)

    def color(errors):
        return np.stack([np.interp(errors, [0, 0.015, 0.03, 0.05], channel) for channel in anchors.T], axis=-1).astype(np.uint8)

    for row_index, (sample, inputs, predictions, scores, view) in enumerate(rows):
        y = 119 + 246 * row_index
        name = f"{view}.npy"
        target = np.load(inputs / "gt_depth" / name)
        foreground = target > 0
        with Image.open(inputs / "images" / view) as image:
            canvas.paste(image.resize((160, 214), Image.Resampling.LANCZOS), (columns[0], y))
        text.text((columns[0], y + 217), f"{sample} · {view[5:8]}", font=bold, fill=ink)
        for x, method in zip(columns[1:], methods, strict=True):
            prediction = np.load(predictions[method] / name)
            valid = foreground & np.isfinite(prediction) & (prediction > 0)
            frame = np.full((*target.shape, 3), [226, 229, 228], dtype=np.uint8)
            frame[foreground & ~valid] = [119, 78, 150]
            frame[valid] = color(np.abs(prediction[valid] - target[valid]) / target[valid])
            canvas.paste(Image.fromarray(frame).resize((160, 214), Image.Resampling.NEAREST), (x, y))
            result = scores[method]["mesh"]
            caption = f"Mesh F@1%H {result['0.01']['fscore']:.1%}" if result else "Fusion support too low"
            text.text((x, y + 220), caption, font=regular, fill=ink)
    y = 866
    text.rectangle((28, y, 41, y + 13), fill=(119, 78, 150))
    text.text((50, y - 3), "Missing depth", font=regular, fill=ink)
    band = np.repeat(color(np.linspace(0, 0.05, 180))[None], 13, axis=0)
    canvas.paste(Image.fromarray(band), (176, y))
    text.text((176, y + 14), "0%", font=regular, fill=ink)
    text.text((331, y + 14), "5%+", font=regular, fill=ink)
    canvas.save(path)


def mean_present(values):
    observed = [value for value in values if value is not None]
    return float(np.mean(observed)) if observed else None


def compare(root, trained, silhouette_runs=None):
    reference_method, candidate_method = "hero", "hero_finetuned"
    methods = METHODS
    output = root / "hero_finetuned_1k"
    if silhouette_runs:
        reference_method, candidate_method = "hero_finetuned_auto", "hero_silhouette"
        methods = {"colmap": "COLMAP PatchMatch", reference_method: "Hero Auto Range",
                   candidate_method: "Hero Silhouette Range", "patchmatchnet": "PatchmatchNet"}
        output = root / "hero_silhouette_1k"
    manifest = load(trained / "manifest.json")
    checkpoint_hash = (trained / "local_checkpoint.sha256").read_text(encoding="ascii").split()[0]
    if set(SAMPLES) & set(manifest["training_scans"]) or not set(SAMPLES) <= set(manifest["held_out_scans"]):
        raise ValueError("Benchmark scans must be excluded from fine-tuning")
    layouts, thumbnails, artifacts = {}, [], {}
    for layout, original in LAYOUTS.items():
        case = root / original
        subjects = []
        for sample in SAMPLES:
            inputs = case / "inputs" / sample
            capture = load(inputs / "capture.json")
            baseline = load(case / "runs" / sample / "comparison.json")["results"]
            new_root = (silhouette_runs if silhouette_runs and layout == "three_level" else output / layout) / sample
            new = load(new_root / "result.json")
            folders = {method: case / "runs" / sample / method for method in baseline}
            if silhouette_runs:
                folders[reference_method] = root / "hero_finetuned_1k" / layout / sample
                baseline[reference_method] = load(folders[reference_method] / "result.json")
                del baseline["hero"]
            folders[candidate_method] = new_root
            scores = {**baseline, candidate_method: new}
            predictions = {}
            range_provenance = {}
            for method, row in scores.items():
                folder = folders[method]
                attempt = folder / row["attempt"]
                predictions[method] = attempt / "predictions"
                mesh = attempt / "mesh.ply"
                if row["mesh"] and sha(mesh) != row["mesh_sha256"]:
                    raise ValueError(f"Mesh hash differs for {mesh}")
                if method == candidate_method or (silhouette_runs and method == reference_method):
                    provenance = load(attempt / "raw_depth/report.json")
                    job = load(attempt / "hero_job.json")
                    if provenance["asset_sha256"]["checkpoint"] != checkpoint_hash:
                        raise ValueError(f"Unexpected trained weights for {sample}")
                    if (job["cameras"] != capture["cameras"] or job["fixed_sources"] != capture["sources"]
                            or Path(job["masks"]).resolve() != (inputs / "masks").resolve()
                            or provenance["image_size"] != capture["cameras"][0]["WH"]
                            or set(provenance["views"]) != set(capture["sources"])
                            or any(set(view["sources"]) != set(capture["sources"][name]) for name, view in provenance["views"].items())):
                        raise ValueError(f"Hero inputs differ from baseline for {sample}")
                if method == candidate_method:
                    if silhouette_runs:
                        if provenance["depth_range_mode"] != "silhouette_hull":
                            raise ValueError(f"Expected silhouette inference for {layout}/{sample}")
                        ranges = {name: dict(source=view["depth_range_source"], bounds=view["depth_range"])
                                  for name, view in provenance["views"].items()}
                        range_provenance = dict(
                            silhouette_views=sum(row["source"] == "silhouette_hull" for row in ranges.values()),
                            fallback_refinement_steps=provenance["refinement_steps"], views=ranges)
                    if row["mesh"]:
                        artifacts[f"meshes/{layout}/{sample}.ply"] = mesh
                    artifacts[f"results/{layout}/{sample}.json"] = folder / "result.json"
            depths = depth_metrics(inputs, capture["cameras"], predictions)
            for method, row in scores.items():
                row["depth"] = depths[method]
            angles = capture["elevation_degrees"]
            ring_size = capture["azimuth_views_per_layer"]
            layers = {}
            for i, angle in enumerate(angles):
                cameras = capture["cameras"][i * ring_size:(i + 1) * ring_size]
                hero = {method: predictions[method] for method in (reference_method, candidate_method)}
                views = {camera["name"]: depth_metrics(inputs, [camera], hero) for camera in cameras}
                layers[str(angle)] = dict(
                    metrics=depth_metrics(inputs, cameras, hero),
                    per_view=views,
                    views_absrel_gt_100pct={method: sum(score[method]["abs_rel"] > 1 for score in views.values())
                                           for method in hero},
                )
            if layout == "three_level":
                high = layers[str(angles[-1])]["per_view"]
                worst = max(high, key=lambda name: high[name][reference_method]["abs_rel"])
                thumbnails.append((sample, inputs, predictions, scores, worst))
            subject = dict(sample=sample, results=scores, hero_by_elevation=layers)
            if silhouette_runs:
                subject["silhouette_depth_ranges"] = range_provenance
            subjects.append(subject)
        means = {}
        for method in methods:
            rows = [subject["results"][method] for subject in subjects]
            means[method] = dict(
                mean_mesh_f01=mean_present([row["mesh"]["0.01"]["fscore"] if row["mesh"] else None for row in rows]),
                mean_mesh_f005=mean_present([row["mesh"]["0.005"]["fscore"] if row["mesh"] else None for row in rows]),
                mesh_successes=sum(row["mesh"] is not None for row in rows),
                mean_foreground_absrel=mean_present([row["depth"]["abs_rel"] for row in rows]),
                mean_common_foreground_absrel=mean_present([row["depth"]["common_abs_rel"] for row in rows]),
                mean_foreground_within_1pct=mean_present([row["depth"]["foreground_within_1pct"] for row in rows]),
                mean_depth_seconds=mean_present([row["timing"]["wall_seconds"] for row in rows]),
            )
        layouts[layout] = dict(elevation_degrees=angles, azimuth_views_per_layer=ring_size, subjects=subjects, sample_means=means)

    save(output / "summary.json", dict(checkpoint_sha256=checkpoint_hash, training_scans=len(manifest["training_scans"]),
                                       held_out_scans=list(SAMPLES), fixed_rendered_cameras=True,
                                       image_size=[768, 1024], sources_per_reference=4, layouts=layouts))
    figures(output / "high_orbit_comparison.png", thumbnails, methods,
            "automatic-range Hero" if silhouette_runs else "official Hero")
    for name in ("summary.json", "high_orbit_comparison.png"):
        artifacts[name] = output / name
    archive_path = output / "meshes_and_metrics.zip"
    with ZipFile(archive_path, "w", ZIP_DEFLATED, compresslevel=5) as archive:
        for member, path in artifacts.items():
            archive.write(path, member)
    with ZipFile(archive_path) as archive:
        if set(archive.namelist()) != set(artifacts) or archive.testzip() is not None:
            raise RuntimeError("The comparison archive did not pass verification")
    print(f"Verified {sum(name.endswith('.ply') for name in artifacts)} fine-tuned meshes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_root", type=Path)
    parser.add_argument("training_results", type=Path)
    parser.add_argument("--silhouette-runs", type=Path, help="Cached three-layer silhouette runs")
    args = parser.parse_args()
    compare(args.benchmark_root.resolve(), args.training_results.resolve(),
            args.silhouette_runs.resolve() if args.silhouette_runs else None)
