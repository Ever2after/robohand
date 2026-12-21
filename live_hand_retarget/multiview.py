"""Fuse hand landmarks from calibrated, timestamp-matched camera views."""

import numpy as np

from robohand.motion.geometry import triangulate


MAX_SKEW_S = .035
PALM = [0, 5, 9, 13, 17]


def matching_frame(primary, candidates):
    if not primary.calibrated or not candidates:
        return None
    nearest = min(candidates, key=lambda frame: abs(frame.timestamp - primary.timestamp))
    if nearest.calibrated and abs(nearest.timestamp - primary.timestamp) <= MAX_SKEW_S:
        return nearest
    return None


def best_frame_group(slot, histories, last_number, now):
    """Choose the newest well-supported group without waiting for a missing view."""
    groups = []
    for primary in histories[slot]:
        if (last_number is not None and primary.number <= last_number) or now - primary.timestamp > .15:
            continue
        others = [(key, pair) for key, history in histories.items() if key != slot
                  if (pair := matching_frame(primary, history)) is not None]
        groups.append((primary, others))
    if groups:
        return max(groups, key=lambda group: (len(group[1]), group[0].timestamp))
    return None, []


def fuse_landmarks(primary, other_views, primary_pixels, fallback, anchored):
    views = [(primary, primary_pixels), *other_views]
    cameras = {index: frame.camera for index, (frame, _) in enumerate(views)}
    observations = {}
    for index, (frame, uv) in enumerate(views):
        h, w = frame.rgb.shape[:2]
        in_view = ((uv >= 0) & (uv < [w, h])).all(axis=1)
        observations[index] = np.column_stack((uv, in_view.astype(float)))
    xyz, weights = triangulate(cameras, observations, max_error_px=5.)
    used = np.isfinite(xyz).all(axis=1) & (weights > 0)
    used &= (primary.camera.camera_from_world[2, :3] @ xyz.T + primary.camera.camera_from_world[2, 3]) > .05
    if anchored:
        used &= np.linalg.norm(xyz - fallback, axis=1) < .12
    if used.sum() < 8 or used[PALM].sum() < 3:
        return None
    # Count only views that supported the fused landmarks after outlier rejection.
    supports = []
    for index, camera in cameras.items():
        uv, depth = camera.project(xyz[used])
        expected = observations[index][used]
        supports.append((depth > 0) & (expected[:, 2] > 0) & (np.linalg.norm(uv - expected[:, :2], axis=1) < 5.))
    support = np.stack(supports)
    count = int((support.sum(axis=1) >= 3).sum())
    if count < 2:
        return None
    # Preserve valid single-view joints for retargeting when fingertips are occluded.
    palm_good = np.asarray(PALM)[used[PALM]]
    filled = fallback.copy()
    if not anchored:
        filled = filled @ primary.camera.world_from_camera[:3, :3].T
    filled += np.median(xyz[palm_good] - filled[palm_good], axis=0)
    filled[used] = xyz[used]
    target = np.zeros((21, 4), dtype=np.float32)
    camera_from_world = primary.camera.camera_from_world
    target[used, :3] = xyz[used] @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    target[used, 3] = weights[used] * np.minimum(support.sum(0) / 2., 1.)
    return filled, target, count
