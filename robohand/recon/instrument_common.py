"""Helpers shared by the instrument trackers: the seven-view needle-holder fit (``fit_tool_motion``), the
anchor-propagated tracker (``track_instruments``) and the automatic pipeline (``instruments``)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .tool_silhouettes import Pose, interpolate


# ---------------------------------------------------------------- hands
HOLD_DISTANCE = .02            # m between the hand mesh and the instrument while it is held


class Hands:
    """The smoothed MANO hands of a take (``hands3d_wilor_mano_smoothed.npz``): their meshes as occluder masks, and
    which hand holds an instrument."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as file:
            self.times = file["times"]
            self.vertices = file["mano_vertices"].astype(float)
            self.faces = file["mano_faces"]
            self.palms = file["palm_rotation"].astype(float)
        self.masks = {}

    def center(self, index, side):
        v = self.vertices[index, side]
        return v.mean(axis=0) if np.isfinite(v).all() else None

    def mask(self, camera, crop, index, shape):
        key = (camera.name, index, tuple(crop["origin"]), tuple(crop["scale"]), shape)
        if key not in self.masks:
            self.masks[key] = self._mask(camera, crop, index, shape)
        return self.masks[key]

    def _mask(self, camera, crop, index, shape):
        out = np.zeros(shape, np.uint8)
        origin, scale = np.asarray(crop["origin"]), np.asarray(crop["scale"])
        for side in range(2):
            v = self.vertices[index, side]
            if not np.isfinite(v).all():
                continue
            pixels = np.rint((camera.project(v) - origin) * scale * 16).astype(np.int32)
            for triangle in pixels[self.faces[side]]:
                cv2.fillConvexPoly(out, triangle, 1, shift=4)
        return out.astype(bool)

    def holder(self, model, pose, index):
        """The hand whose mesh comes within HOLD_DISTANCE of the instrument at ``index``, or None."""
        tool = model.world_vertices(pose)
        distances = [cKDTree(v).query(tool)[0].min() if np.isfinite(v := self.vertices[index, side]).all() else np.inf
                     for side in range(2)]
        side = int(np.argmin(distances))
        return side if distances[side] < HOLD_DISTANCE else None

    def carry(self, pose, side, start, index):
        """``pose`` moved rigidly with hand ``side`` from frame ``start`` to frame ``index``."""
        a, b = self.center(start, side), self.center(index, side)
        if a is None or b is None or not (np.isfinite(self.palms[start, side]).all()
                                          and np.isfinite(self.palms[index, side]).all()):
            return None
        relative = Rotation.from_matrix(self.palms[index, side]) * Rotation.from_matrix(self.palms[start, side]).inv()
        return Pose(b + relative.apply(pose.position - a), relative * pose.rotation, pose.opening)


# ---------------------------------------------------------------- masks
SKIN = dict(red_blue=25, red_green=7)


def iou(a, b):
    """Intersection over union of two boolean masks (0 when both are empty)."""
    return (a & b).sum() / max(1, (a | b).sum())


def skin(image):
    """Pixels of a BGR image red enough to be skin or the silicone pad rather than a metal instrument."""
    blue, green, red = image.astype(np.int16).transpose(2, 0, 1)
    return (red - blue > SKIN["red_blue"]) & (red - green > SKIN["red_green"])


def mask_prompt(mask, offset_px=11):
    """Select interior positives along the visible tool and background negatives ``offset_px`` to either side."""
    y, x = np.nonzero(mask)
    if len(x) < 40:
        return None
    xy = np.column_stack((x, y))
    center = xy.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(xy.T))
    along = (xy - center) @ axes[:, 1]
    lo, hi = np.percentile(along, [10, 90])
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    positives = [xy[np.argmax(distance[y, x] - .65 * np.abs(along - target))]
                 for target in np.linspace(lo, hi, 4)]
    negative = []
    for point in positives[::2]:
        for sign in (-1, 1):
            p = np.rint(point + sign * offset_px * axes[:, 0]).astype(int)
            if (0 <= p).all() and (p < mask.shape[::-1]).all() and not mask[p[1], p[0]]:
                negative.append(p)
    return ((np.asarray(positives + negative) / mask.shape[::-1]).tolist(),
            [1] * len(positives) + [0] * len(negative))


# ---------------------------------------------------------------- fitted views
def view_evidence(views, model, pose):
    vertices = model.world_vertices(pose)
    return {v.camera.name: v.measure(v.render(model, vertices), limit=45.) for v in views}


def supporting_views(evidence):
    return [name for name, (iou, rim) in evidence.items() if iou >= .12 and rim <= 20.]


# ---------------------------------------------------------------- poses over time
NEIGHBOUR_FRAMES = 7           # farthest fitted neighbour used for the temporal prediction
SPIKE_MM = 80.                 # departure of either end from the neighbours' interpolation that marks a wrong fit


def neighbour_prediction(poses, times, index):
    """Time-weighted interpolation between the nearest fitted frames on both sides, or None at a run end."""
    before = next((j for j in range(index - 1, index - 1 - NEIGHBOUR_FRAMES, -1) if j in poses), None)
    after = next((j for j in range(index + 1, index + 1 + NEIGHBOUR_FRAMES) if j in poses), None)
    if before is None or after is None:
        return None
    return interpolate(poses[before], poses[after], (times[index] - times[before]) / (times[after] - times[before]))


def drop_spikes(estimates, times, length):
    """Remove fits whose ends (origin and the point ``length`` along the axis) leave the path of their fitted
    neighbours by more than SPIKE_MM: a mask on the wrong object in a frame or two. A turn about the
    instrument's own axis moves neither end. Worst first, so a spike does not condemn the neighbours it pulls
    along. Returns the removed indices."""
    def ends(pose):
        return np.stack((pose.position, pose.position + length * pose.rotation.as_matrix()[:, 0]))

    removed = []
    while True:
        worst, score = None, SPIKE_MM
        for index in estimates:
            prior = neighbour_prediction(estimates, times, index)
            if prior is None:
                continue
            moved = 1000 * np.linalg.norm(ends(estimates[index]) - ends(prior), axis=1).max()
            if moved > score:
                worst, score = index, moved
        if worst is None:
            return removed
        del estimates[worst]
        removed.append(worst)


# ---------------------------------------------------------------- physical plausibility
SUPPORT_HAND_M = .04           # an instrument this close to a hand mesh may be held by it ...
SUPPORT_TABLE_M = .04          # ... else it must lie on the table: lowest point this close to the board plane
WORK_VOLUME = np.array([[-.25, .55], [-.45, .25], [-.03, .45]])   # m, board frame (x, y, z): where instruments go


def in_work_volume(vertices):
    return not ((vertices < WORK_VOLUME[:, 0]) | (vertices > WORK_VOLUME[:, 1])).any()


def supported(model, hands, pose, index):
    """Whether ``pose`` is physically possible at frame ``index``: inside WORK_VOLUME, and held (a hand mesh
    within SUPPORT_HAND_M) or lying on the table (lowest point within SUPPORT_TABLE_M of the board plane).
    An instrument does not float: a fit in mid-air with no hand near it matched something else."""
    vertices = model.world_vertices(pose)
    if not in_work_volume(vertices):
        return False
    if vertices[:, 2].min() < SUPPORT_TABLE_M:
        return True
    return any(np.isfinite(hand := hands.vertices[index, side]).all()
               and cKDTree(hand).query(vertices)[0].min() < SUPPORT_HAND_M for side in range(2))


# ---------------------------------------------------------------- geometry
# The model axis that is normal to the table when the instrument lies flat
FLAT_NORMAL = {"needle_holder": (0., 0., 1.), "forceps": (0., 1., 0.), "scalpel_handle": (0., 0., 1.),
               "retractor": (0., 0., 1.), "scissors": (0., 0., 1.)}


def reference_points(name, model, length):
    """Model-frame points that annotations name: (back, tip) at zero opening."""
    model.world_vertices(Pose(np.zeros(3), Rotation.identity(), 0.))
    site = {model.model.site(i).name: model.data.site_xpos[i].copy() for i in range(model.model.nsite)}
    if name in ("needle_holder", "scissors"):
        return (site["ring_a"] + site["ring_b"]) / 2, (site["tip_a"] + site["tip_b"]) / 2
    if name == "forceps":
        return np.zeros(3), (site["tip_a"] + site["tip_b"]) / 2
    return np.zeros(3), np.array([length, 0., 0.])


def camera_ray(camera, uv):
    """The ray (centre, unit direction) through pixel ``uv`` of ``camera``, in the board frame."""
    direction = camera.R.T @ np.r_[camera.normalize(np.asarray(uv, float)[None])[0], 1.]
    return camera.center, direction / np.linalg.norm(direction)
