"""Run recent calibrated depth models on the fixed THuman 0013 capture."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "outputs/depth_benchmark"
INPUTS = BENCH / "1k_three_level/inputs/0013"
ASSETS = BENCH / "assets"
OUTPUT = BENCH / "recent_mvs_0013"
REPOS = {"casdiffmvs": "DiffMVS", "monomvsnet": "MonoMVSNet", "da3_base": "Depth-Anything-3"}
CHECKPOINTS = {
    "casdiffmvs": ("DiffMVS/casdiffmvs_blendmvg.ckpt",),
    "monomvsnet": ("MonoMVSNet/bld_best.ckpt", "MonoMVSNet/pre_trained_weights/depth_anything_v2_vits.pth",
                   "MonoMVSNet/pre_trained_weights/TEED_model.pth"),
    "da3_base": ("DA3-BASE/config.json", "DA3-BASE/model.safetensors"),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def camera_arrays(cameras, size):
    intrinsics = np.array([camera["K"] for camera in cameras], dtype=np.float32)
    extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None], len(cameras), axis=0)
    for index, camera in enumerate(cameras):
        intrinsics[index, :2] *= (np.array(size) / camera["WH"])[:, None]
        # COLMAP stores the top-left pixel center at (0.5, 0.5).
        intrinsics[index, :2, 2] -= 0.5
        extrinsics[index, :3] = camera["cam_from_world"]
    return intrinsics, extrinsics


def load_model(backend, repo, size):
    import torch

    if backend == "da3_base":
        sys.path.insert(0, str(repo / "src"))
        from depth_anything_3.api import DepthAnything3

        return DepthAnything3.from_pretrained(str(ASSETS / "DA3-BASE"), strict=True)

    sys.path.insert(0, str(repo))
    if backend == "casdiffmvs":
        from models.diffusion import CasDiffMVS

        config = argparse.Namespace(numdepth_initial=48, scale=[0., .125, .025],
                                    timesteps=[1000, 1000, 1000], sampling_timesteps=[0, 1, 1],
                                    ddim_eta=[0., 1., 1.], stage_iters=[1, 3, 3],
                                    cost_dim_stage=[4, 4, 4], CostNum=[0, 4, 4],
                                    hidden_dim=[0, 32, 20], context_dim=[32, 32, 16],
                                    unet_dim=[0, 16, 8], min_radius=.125, max_radius=8)
        model = CasDiffMVS(config, test=True)
    else:
        from models.monomvsnet import MonoMVSNet

        os.chdir(repo)
        model = MonoMVSNet(group_cor=True, group_cor_dim=[8, 8, 4, 4], inverse_depth=True,
                           max_h=size[1], max_w=size[0])
    state = torch.load(ASSETS / CHECKPOINTS[backend][0], map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(state, strict=True)
    return model


def estimate(backend, model, rgb, intrinsics, extrinsics, bounds, device):
    import torch

    if backend == "da3_base":
        result = model.inference(rgb, extrinsics=extrinsics, intrinsics=intrinsics,
                                 align_to_input_ext_scale=True, ref_view_strategy="first",
                                 process_res=rgb[0].shape[0])
        depth = result.depth[0]
        if not np.allclose(result.intrinsics[0], intrinsics[0], atol=1e-4):
            raise RuntimeError("DA3 preprocessing changed the supplied pixel grid")
        return depth

    raw = [torch.from_numpy(image).permute(2, 0, 1).contiguous()[None].to(device) for image in rgb]
    images = [image.float() / 255 for image in raw]
    projection = np.zeros((1, len(rgb), 2, 4, 4), dtype=np.float32)
    projection[0, :, 0] = extrinsics
    projection[0, :, 1, :3, :3] = intrinsics
    projections = {}
    for index, factor in enumerate((0.125, 0.25, 0.5, 1), 1):
        stage = projection.copy()
        stage[:, :, 1, :2] *= factor
        projections[f"stage{index}"] = torch.from_numpy(stage).to(device)
    near, far = bounds
    if backend == "casdiffmvs":
        disparities = torch.linspace(1 / far, 1 / near, 384, device=device)[None]
        depth = model(images, projections, disparities)["depth"][-1]
    else:
        bounds_tensor = torch.tensor([[near, far]], device=device)
        depth = model(images, raw, projections, bounds_tensor)["depth"]
    return depth[0].float().cpu().numpy()


def inference(args):
    local_dependencies = ASSETS / "recent_mvs_deps"
    if local_dependencies.is_dir():
        sys.path.insert(0, str(local_dependencies))
    import torch

    backend = args.backend
    repo = ASSETS / REPOS[backend]
    capture = load(INPUTS / "capture.json")
    by_name = {camera["name"]: camera for camera in capture["cameras"]}
    names = [args.smoke] if args.smoke else list(by_name)
    capture_size = by_name[names[0]]["WH"]
    multiple = 14 if backend == "da3_base" else 32
    size = (round(args.resolution * capture_size[0] / capture_size[1] / multiple) * multiple,
            args.resolution)
    if min(size) <= 0 or size[1] % multiple:
        raise ValueError(f"Inference size {size} must be a positive multiple of {multiple}")
    output = OUTPUT / ("smoke" if args.smoke else "runs") / backend
    attempt = output / (f"{size[0]}x{size[1]}" if args.smoke else "attempt_01")
    predictions = attempt / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    timing_path = attempt / "depth_timing.json"
    if timing_path.exists():
        timing = load(timing_path)
        if (timing["resolution_wh"] != list(size) or timing["device"] != args.device
                or timing["references"] != names):
            raise RuntimeError(f"Existing run has different settings: {timing_path}")
        print(f"Reusing completed {timing_path}", flush=True)
        return
    build = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
             "resolution_wh": size, "capture_wh": capture_size, "device": args.device,
             "references": names, "sources": {name: capture["sources"][name] for name in names}}
    if backend != "da3_base":
        build["depth_bounds"] = capture["depth_bounds"]
    else:
        build["depth_scale"] = "DA3 alignment to calibrated camera poses within each five-view group"
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    is_cuda = args.device == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model = load_model(backend, repo, size).to(args.device).eval()
    model_load_seconds = time.monotonic() - start
    seconds = {}
    with torch.inference_mode():
        for name in names:
            # Retry each reference independently and reproduce its diffusion noise.
            torch.manual_seed(123 + by_name[name]["image_id"])
            begin = time.monotonic()
            views = [name, *capture["sources"][name]]
            if len(set(views)) != 5:
                raise RuntimeError(f"Expected one reference and four distinct sources for {name}")
            rgb = []
            for view in views:
                with Image.open(INPUTS / "images" / view) as image:
                    array = np.array(image.convert("RGB"))
                rgb.append(cv2.resize(array, size, interpolation=cv2.INTER_AREA) if tuple(capture_size) != size else array)
            depths = estimate(backend, model, rgb, *camera_arrays([by_name[view] for view in views], size),
                              capture["depth_bounds"], args.device)
            if depths.shape != size[::-1] or not np.any(np.isfinite(depths) & (depths > 0)):
                raise RuntimeError(f"{name} unexpected or empty depth map with shape {depths.shape}")
            depth = cv2.resize(depths, tuple(capture_size), interpolation=cv2.INTER_LINEAR)
            destination = predictions / f"{name}.npy"
            with destination.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, depth.astype(np.float32, copy=False))
            destination.with_suffix(".tmp").replace(destination)
            seconds[name] = time.monotonic() - begin
            print(f"{backend} {name} {size[0]}x{size[1]} {seconds[name]:.2f}s", flush=True)
    if not args.smoke:
        workspace = attempt / "workspace"
        shutil.copytree(INPUTS / "images", workspace / "images", dirs_exist_ok=True)
        shutil.copytree(INPUTS / "sparse", workspace / "sparse", dirs_exist_ok=True)
        stereo = workspace / "stereo"
        stereo.mkdir(exist_ok=True)
        (stereo / "fusion.cfg").write_text("\n".join(names) + "\n", encoding="ascii")
    build.update(inference_seconds_by_reference=seconds, wall_seconds=time.monotonic() - start,
                 model_load_seconds=model_load_seconds)
    if is_cuda:
        build.update(cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                     cuda_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    save(timing_path, build)


def evaluate(smoke):
    from benchmark_depth import depth_metrics, run_backend
    from core import sha

    os.chdir(ROOT)
    capture = load(INPUTS / "capture.json")
    base = {
        "colmap": BENCH / "1k_three_level/runs/0013/colmap",
        "hero_silhouette": ROOT / "outputs/hero_range_ablation/meshes/0013",
        "patchmatchnet": BENCH / "1k_three_level/runs/0013/patchmatchnet",
    }
    results = {name: load(path / "result.json") for name, path in base.items()}
    predictions = {name: path / results[name]["attempt"] / "predictions" for name, path in base.items()}
    cameras = capture["cameras"]
    if smoke:
        results = {}
        cameras = [camera for camera in cameras if camera["name"] == smoke]
        for backend in REPOS:
            for timing in sorted((OUTPUT / "smoke" / backend).glob("*/depth_timing.json")):
                record = load(timing)
                if record["references"] == [smoke]:
                    label = f"{backend}/{timing.parent.name}"
                    results[label] = record
                    predictions[label] = timing.parent / "predictions"
        summary = dict(reference=smoke, runs=results, depth=depth_metrics(INPUTS, cameras, predictions))
        save(OUTPUT / "smoke_summary.json", summary)
        return

    for backend in REPOS:
        path = OUTPUT / "runs" / backend
        if (path / "attempt_01/depth_timing.json").is_file():
            results[backend] = run_backend(backend, INPUTS, capture, INPUTS / "sparse", path)
            predictions[backend] = path / results[backend]["attempt"] / "predictions"
    per_view = {camera["name"]: depth_metrics(INPUTS, [camera], predictions) for camera in cameras}
    high_ring = cameras[-capture["azimuth_views_per_layer"]:]
    checkpoints = {backend: {path: sha(ASSETS / path) for path in CHECKPOINTS[backend]}
                   for backend in REPOS if backend in results}
    summary = dict(sample=capture["sample"], views=len(cameras), capture_wh=cameras[0]["WH"],
                   elevation_degrees=capture["elevation_degrees"], high_ring_references=[c["name"] for c in high_ring],
                   results=results, checkpoint_sha256=checkpoints, per_view=per_view,
                   all_views=depth_metrics(INPUTS, cameras, predictions),
                   high_ring=depth_metrics(INPUTS, high_ring, predictions))
    save(OUTPUT / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    infer = commands.add_parser("infer")
    infer.add_argument("backend", choices=REPOS)
    infer.add_argument("--resolution", type=int, required=True)
    infer.add_argument("--smoke", metavar="VIEW")
    infer.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--smoke", metavar="VIEW")
    args = parser.parse_args()
    if args.command == "infer":
        inference(args)
    else:
        evaluate(args.smoke)


if __name__ == "__main__":
    main()
