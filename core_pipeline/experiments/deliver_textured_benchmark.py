"""Texture and package the 1K benchmark meshes using the project texture stage."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from benchmark_depth import CORE, ROOT, load, save, sha
from core import command


METHODS = {"colmap": "COLMAP_PatchMatch", "hero_silhouette": "MVSAnywhere_Hero_Silhouette",
           "patchmatchnet": "PatchmatchNet"}
REPORTS = ("validation.json", "texture_report.json", "geometry_report.json")


def inspect_model(folder, expected):
    model = folder / "model"
    validation = load(folder / "validation.json")
    report = load(folder / "texture_report.json")
    if not validation["passed"] or not validation["all_faces_and_winding_preserved"] or validation["triangles"] != expected:
        raise ValueError(f"Mesh validation failed in {folder}")
    if report["strict_depth_faces"] + report["visibility_only_fallback_faces"] + report["gray_unknown_faces"] != expected:
        raise ValueError(f"Texture face count differs in {folder}")
    with (model / "model.obj").open(encoding="ascii") as file:
        if not any(line.strip() == "mtllib model.mtl" for line in (file.readline() for _ in range(4))):
            raise ValueError(f"OBJ material reference missing in {folder}")
    with (model / "model.mtl").open(encoding="ascii") as file:
        textures = [line.split(maxsplit=1)[1].strip() for line in file if line.startswith("map_Kd ")]
    if not textures or any(not (model / image).resolve().is_relative_to(model.resolve()) or
                           not (model / image).is_file() for image in textures):
        raise ValueError(f"Missing projected textures in {folder}")
    return report, len(textures)


def execute(case, input_folder, source, result, options, resources, blender):
    destination = case / "textured"
    mesh = source / "mesh.ply"
    if sha(mesh) != result["mesh_sha256"]:
        raise ValueError(f"Input mesh hash does not match the benchmark: {mesh}")
    cameras = load(input_folder / "capture.json")["cameras"]
    depths = source / "workspace/stereo/depth_maps"
    for camera in cameras:
        if not (depths / f"{camera['name']}.geometric.bin").is_file():
            raise ValueError(f"Missing matching depth map for {camera['name']}: {depths}")
    if not destination.is_dir():
        case.mkdir(parents=True, exist_ok=True)
        number = 1 + len(list(case.glob("attempt_*")))
        staging = case / f"attempt_{number:02d}"
        staging.mkdir()
        job = staging / "job.json"
        save(job, dict(mesh=str(mesh), output=str(staging), images=str(input_folder / "images"),
                       masks=str(input_folder / "masks"), depth_dir=str(depths), depth_suffix="geometric",
                       pointcloud=str(source / "points.ply"), cameras=cameras,
                       texture=options, blender=str(blender), preview=False, resources=resources))
        print(f"{case.parent.parent.name}/{case.parent.name}/{case.name}: texturing {result['mesh_triangles']:,} triangles", flush=True)
        timing = command([sys.executable, CORE / "texture.py", job], staging / "texture.log",
                         resources["stage_timeout_seconds"], resources["cpu_threads"], resources["max_process_memory_gb"])
        inspect_model(staging, result["mesh_triangles"])
        save(staging / "source.json", dict(mesh_sha256=result["mesh_sha256"], options=options,
                                           elapsed_seconds=timing["seconds"], peak_rss=timing["sampled_peak_RSS"]))
        staging.rename(destination)
    source_record = load(destination / "source.json")
    if source_record["mesh_sha256"] != result["mesh_sha256"] or source_record["options"] != options:
        raise ValueError(f"Cached texture did not use the expected mesh or parameters: {destination}")
    report, images = inspect_model(destination, result["mesh_triangles"])
    return destination, dict(texture_images=images, **source_record, **report)


def package(output, layout, rows, entries):
    name = f"1k_{layout}_textured_meshes.zip"
    pending = output / f"{name}.tmp"
    instructions = ("解压整个压缩包，打开对应样本和后端目录中的 model/model.obj。\n"
                    "请把 model.mtl 和 textures 文件夹与 model.obj 放在一起。\n"
                    "预览时使用材质或纹理模式。模型坐标沿用重建实验中的归一化尺度。\n"
                    "多视角贴图依据原图、掩码、深度一致性和网格可见性。灰色表示缺少可靠贴图的面。\n"
                    "texture_report.json 记录各模型的贴图覆盖率和可见性回退面数。\n")
    with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("README.txt", instructions)
        for folder, destination in entries:
            paths = [*sorted((destination / "model").rglob("*")), *(destination / report for report in REPORTS)]
            for path in paths:
                if path.is_file():
                    archive.write(path, f"{folder}/{path.relative_to(destination).as_posix()}")
    with ZipFile(pending) as archive:
        if archive.testzip() is not None or sum(name.endswith("/model.obj") for name in archive.namelist()) != len(rows):
            raise ValueError(f"Invalid delivery package: {pending}")
    archive_path = output / name
    pending.replace(archive_path)
    return dict(file=name, bytes=archive_path.stat().st_size, sha256=sha(archive_path), models=len(rows))


def main(output, memory_gib, samples, package_only):
    root = ROOT / "outputs/depth_benchmark"
    silhouette = root / "hero_silhouette_1k"
    summary = load(silhouette / "summary.json")
    layouts = {"dual": (root / "factorial/dual_1024", silhouette / "dual"),
               "three_level": (root / "1k_three_level", root.parent / "hero_range_ablation/meshes")}
    config = load(CORE / "config.example.json")
    options = config["texture"]
    resources = {**config["resources"], "max_process_memory_gb": memory_gib}
    blender = ROOT / "tools/blender-4.5.15-windows-x64/blender.exe"
    rows, entries, failures = defaultdict(list), defaultdict(list), []
    output.mkdir(parents=True, exist_ok=True)
    for layout, (baseline, hero) in layouts.items():
        for subject in summary["layouts"][layout]["subjects"]:
            sample = subject["sample"]
            if samples and sample not in samples:
                continue
            for method, label in METHODS.items():
                result = subject["results"][method]
                source = (hero / sample if method == "hero_silhouette" else baseline / "runs" / sample / method) / result["attempt"]
                relative = Path(sample) / label
                case = output / layout / relative
                try:
                    if package_only and not (case / "textured/source.json").is_file():
                        raise ValueError(f"Missing completed model for {layout}/{relative.as_posix()}")
                    destination, report = execute(case, baseline / "inputs" / sample, source, result, options, resources, blender)
                    rows[layout].append(dict(sample=sample, backend=label, **report))
                    entries[layout].append((relative.as_posix(), destination))
                    print(f"{layout}/{relative.as_posix()}: {report['colored_face_fraction']:.2%} textured", flush=True)
                except (OSError, ValueError, RuntimeError):
                    traceback.print_exc()
                    failures.append(f"{layout}/{relative.as_posix()}")
    if failures:
        raise RuntimeError(f"Unfinished texture models: {failures}")
    if samples:
        return
    if any(len(rows[layout]) != 9 for layout in layouts):
        raise ValueError("Expected nine textured models per orbit layout")
    packages = {layout: package(output, layout, rows[layout], entries[layout]) for layout in layouts}
    save(output / "delivery_summary.json", dict(resolution=[768, 1024], packages=packages, results=rows))
    print("Verified all 18 textured models and both delivery archives", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--sample", nargs="+", choices=("0000", "0013", "0018"))
    parser.add_argument("--package-only", action="store_true")
    args = parser.parse_args()
    main(args.output.resolve(), args.memory_gib, args.sample, args.package_only)
