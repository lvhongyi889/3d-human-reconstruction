"""Recover camera-Z search bounds from calibrated views of a static subject."""

from math import ceil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def silhouette_hull_depth_ranges(cameras, masks, *, mask_transform=None):
    """Return conservative per-view bounds in COLMAP units, or omit unsupported views."""
    masks = Path(masks)
    views = []
    projectors = []
    centers = []
    dilation_kernel = np.ones((9, 9), dtype=np.uint8)
    for camera in cameras:
        width, height = camera['WH']
        mask_size = tuple(max(1, round(side * min(1.0, 1024 / max(width, height)))) for side in (width, height))
        with Image.open(masks / (camera['name'] + '.png')) as image:
            if image.size != (width, height):
                raise ValueError(f"Silhouette and camera raster differ for {camera['name']}")
            mask = image.convert('L').resize(mask_size, Image.Resampling.NEAREST).point(lambda value: 255 if value > 127 else 0)
        if mask_transform is not None:
            mask = mask_transform(mask, camera['name'])
        pixels = np.asarray(mask)
        ys, xs = np.nonzero(pixels)
        if not 64 <= len(xs) <= .98 * pixels.size:
            continue

        K = np.asarray(camera['K'], dtype=np.float64).copy()
        K[0] *= mask_size[0] / width
        K[1] *= mask_size[1] / height
        pose = np.asarray(camera['cam_from_world'], dtype=np.float64)
        rotation, translation = pose[:, :3], pose[:, 3]
        center = -rotation.T @ translation
        # Backproject the center of the tight silhouette rectangle.
        ray = rotation.T @ np.linalg.solve(K, [(xs.min()+xs.max()+1)/2, (ys.min()+ys.max()+1)/2, 1])
        ray /= np.linalg.norm(ray)
        projectors.append(np.eye(3) - np.outer(ray, ray))
        centers.append(center)
        views.append((pose, K @ pose, cv2.dilate(pixels, dilation_kernel) > 0))

    if len(views) < 5:
        return {}
    projectors, centers = np.asarray(projectors), np.asarray(centers)
    system = projectors.sum(axis=0)
    eigenvalues = np.linalg.eigvalsh(system)
    # A narrow camera arc gives an unreliable intersection of the center rays.
    if eigenvalues[0] < .05 * eigenvalues[-1]:
        return {}
    center = np.linalg.solve(system, np.einsum('nij,nj->i', projectors, centers))
    radius = .75 * np.median(np.linalg.norm(centers - center, axis=1))
    if not np.isfinite(radius) or radius <= 0:
        return {}

    offsets = np.linspace(-radius, radius, 64)
    grid = np.stack(np.meshgrid(offsets, offsets, offsets, indexing='ij'), axis=-1).reshape(-1, 3) + center
    votes = np.zeros(len(grid), dtype=np.int32)
    active = np.arange(len(grid))
    required = ceil(.8 * len(views))
    for index, (pose, projection, mask) in enumerate(views):
        candidates = grid[active]
        projected = np.einsum('ij,nj->ni', projection[:, :3], candidates) + projection[:, 3]
        valid = np.einsum('j,nj->n', pose[2, :3], candidates) + pose[2, 3] > 0
        coordinates = projected[valid, :2] / projected[valid, 2:3]
        height, width = mask.shape
        x, y = coordinates.T
        visible = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        votes[active[np.flatnonzero(valid)[visible]]] += mask[y[visible].astype(int), x[visible].astype(int)]
        remaining = len(views) - index - 1
        active = active[votes[active] + remaining >= required]
        if len(active) < 8:
            return {}

    hull = grid[active]
    if len(hull) < 8 or np.any(np.abs(hull - center) >= .999 * radius):
        return {}
    padding = np.sqrt(3) * (offsets[1] - offsets[0])
    ranges = {}
    for camera in cameras:
        depth_axis = np.asarray(camera['cam_from_world'], dtype=np.float64)[2]
        depths = np.einsum('j,nj->n', depth_axis[:3], hull) + depth_axis[3]
        near, far = float(depths.min() - padding), float(depths.max() + padding)
        if 0 < near < far and np.isfinite(far):
            ranges[camera['name']] = (near, far)
    return ranges


def predict_with_depth_range(model, current, source, refinement_steps, bounds=None, *, return_mask=False):
    """Use silhouette bounds directly and apply the requested automatic policy on fallback."""
    if bounds is not None:
        current['min_depth'], current['max_depth'] = bounds
    return model('test', current, source, unbatched_matching_encoder_forward=True,
                 return_mask=return_mask, estimate_depth_range=bounds is None,
                 num_refinement_steps=refinement_steps if bounds is None else 0)
