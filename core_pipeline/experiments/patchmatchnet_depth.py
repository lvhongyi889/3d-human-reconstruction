"""Run the paper-release PatchmatchNet on a shared calibrated capture."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch


def infer(source, inputs, output):
    sys.path.insert(0, str(source))
    from models.net import PatchmatchNet

    checkpoint = source / "checkpoints/model_000007.ckpt"
    with checkpoint.open("rb") as stream:
        weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if weights_hash != "e90fc16f7a7680085d4c52b31f1098ea34ede4c0f26faeaf863560bef2189d59":
        raise ValueError("Expected the PatchmatchNet paper release checkpoint")
    capture = json.loads((inputs / "capture.json").read_text(encoding="utf-8"))
    cameras = capture["cameras"]
    width, height = cameras[0]["WH"]
    output.mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = PatchmatchNet([0.005, 0.0125, 0.025], [6, 4, 2], [1, 2, 2], [8, 8, 16], [0, 8, 16], [9, 9, 9])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
    model.cuda().eval()
    depth_min, depth_max = (torch.tensor([value], device="cuda") for value in capture["depth_bounds"])
    images, projections = {}, {}
    for camera in cameras:
        name = camera["name"]
        image = np.array(Image.open(inputs / "images" / name).convert("RGB"), dtype=np.float32) / 255
        K = np.asarray(camera["K"], dtype=np.float32)
        pose = np.eye(4, dtype=np.float32)
        pose[:3] = camera["cam_from_world"]
        images[name], projections[name] = {}, {}
        for stage in range(4):
            scale = 2 ** stage
            label = f"stage_{stage}"
            resized = image if stage == 0 else cv2.resize(image, (width // scale, height // scale), interpolation=cv2.INTER_LINEAR)
            images[name][label] = resized.transpose(2, 0, 1)
            K_stage = K.copy()
            K_stage[:2] /= scale
            K_stage[:2, 2] -= 0.5
            matrix = pose.copy()
            matrix[:3] = K_stage @ pose[:3]
            projections[name][label] = matrix

    timings = {}
    with torch.inference_mode():
        for camera in cameras:
            name = camera["name"]
            group = [name, *capture["sources"][name]]
            imgs = {stage: torch.from_numpy(np.stack([images[view][stage] for view in group])[None]).cuda()
                    for stage in images[name]}
            projs = {stage: torch.from_numpy(np.stack([projections[view][stage] for view in group])[None]).cuda()
                     for stage in projections[name]}
            torch.cuda.synchronize()
            start = time.monotonic()
            prediction = model(imgs, projs, depth_min, depth_max)
            depth = prediction["refined_depth"]["stage_0"][0, 0].cpu().numpy()
            confidence = prediction["photometric_confidence"][0].cpu().numpy()
            timings[name] = time.monotonic() - start
            if depth.shape != (height, width) or not np.isfinite(depth).all():
                raise ValueError(f"Invalid depth map for {name}")
            np.savez_compressed(output / f"{name}.npz", depth=depth, confidence=confidence)
            print(f"{name}: {timings[name]:.3f} s", flush=True)
    report = dict(views=timings, checkpoint_sha256=weights_hash,
                  peak_torch_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    infer(args.source.resolve(), args.inputs, args.output)
