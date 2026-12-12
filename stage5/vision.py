"""Fit the authored wafer outline and handle to a calibrated head image."""

import cv2
import numpy as np

from stage4.math3d import inverse, points


HEAD = "first_person_camera_rgb"
FOCAL = 198.967
PRINCIPAL = np.array([320., 240.])
PICKUP = np.array([.0096, -.4322, .765])
SEAT = np.array([-.5224, -.2491, .9907])
azimuths = np.linspace(0, 2 * np.pi, 48, endpoint=False)
RIM = np.column_stack((.152 * np.cos(azimuths), .152 * np.sin(azimuths), np.full(48, .005)))
BAR = np.column_stack((np.linspace(-.060, .060, 12), np.zeros(12), np.full(12, .050)))


def project(camera, world_points):
    camera_points = points(inverse(camera), world_points)
    depth = camera_points[..., 2]
    xy = camera_points[..., :2] * FOCAL / np.maximum(depth[..., None], .01) + PRINCIPAL
    return xy, depth


def edge_distance(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 16, 42)
    return cv2.distanceTransform(255 - edges, cv2.DIST_L2, cv2.DIST_MASK_5)


def samples(distance, camera, candidates):
    uv, depth = project(camera, candidates)
    pixels = np.rint(uv).astype(int)
    height, width = distance.shape
    x, y = np.moveaxis(pixels, -1, 0)
    valid = (depth > .08) & (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1)
    return np.where(valid, distance[y.clip(0, height - 1), x.clip(0, width - 1)], 20.)


def locate_wafer(rgb, camera, seed, radius=.060, height=0., tray_aligned=False):
    """Estimate center and handle yaw, with optional bounded height search."""
    if rgb is None:
        return None
    distance = edge_distance(rgb)
    offsets = np.linspace(-radius, radius, 11)
    heights = np.linspace(-height, height, 5) if height else [0.]
    mesh = np.stack(np.meshgrid(offsets, offsets, heights), axis=-1).reshape(-1, 3)
    centers = np.asarray(seed) + mesh
    rim = samples(distance, camera, centers[:, None, :] + RIM)
    rim_score = np.mean(np.minimum(rim, 7.), axis=1)
    # The complete circle is more distinctive than isolated specular edges.
    top = np.argsort(rim_score)[:12]
    # The tray constrains the reset orientation. Restrict its shallow
    # handle fit so a glint across the disk cannot be selected as the bar.
    angles = (np.linspace(-.14, .14, 15) if tray_aligned
              else np.linspace(-np.pi / 2, np.pi / 2, 19, endpoint=False))
    bar = np.broadcast_to(BAR, (len(angles), *BAR.shape)).copy()
    bar[:, :, 0] *= np.cos(angles)[:, None]
    bar[:, :, 1] = BAR[None, :, 0] * np.sin(angles)[:, None]
    handle = samples(distance, camera, centers[top, None, None, :] + bar[None])
    costs = rim_score[top, None] + .24 * np.minimum(handle, 6.).mean(axis=-1)
    position_weight = .85 if tray_aligned else .15
    costs += position_weight * np.linalg.norm(mesh[top], axis=1)[:, None] / max(radius, .001)
    if tray_aligned:
        costs += .45 * np.abs(angles)[None, :] / .14
    center_id, angle_id = np.unravel_index(costs.argmin(), costs.shape)
    selected = top[center_id]
    if rim_score[selected] > 3.4 or (rim[selected] < 2.5).mean() < .40:
        return None
    return centers[selected], float(angles[angle_id])
