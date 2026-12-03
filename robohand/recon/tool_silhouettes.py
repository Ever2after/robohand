"""Needle-holder geometry, projection, and silhouette loss for the seven-view fit."""
from __future__ import annotations

from dataclasses import dataclass
import itertools

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

from ..sim.forceps import ForcepsSpec, mjcf as forceps_mjcf
from ..sim.needle_holder import NeedleHolderSpec, mjcf as needle_holder_mjcf
from ..sim.scalpel_handle import mjcf as scalpel_mjcf
from ..sim.retractor import mjcf as retractor_mjcf
from ..sim.scissors import SPEC as SCISSORS, mjcf as scissors_mjcf
from ..sim.tool_replay import sample_pose

KERNEL = np.ones((3, 3), np.uint8)
BOX = np.asarray(list(itertools.product((-1, 1), repeat=3)), dtype=float)
LONGITUDE = np.arange(10) * (2 * np.pi / 10)
LATITUDE = np.linspace(-np.pi / 2, np.pi / 2, 5)[:, None]
CAPSULE_DIRECTIONS = np.stack(np.broadcast_arrays(
    np.cos(LONGITUDE) * np.cos(LATITUDE),
    np.sin(LONGITUDE) * np.cos(LATITUDE),
    np.sin(LATITUDE),
), axis=-1).reshape(-1, 3)


@dataclass
class Pose:
    position: np.ndarray
    rotation: Rotation
    opening: float

    @classmethod
    def from_anchor(cls, row):
        return cls(np.asarray(row["position_m"]), Rotation.from_quat(row["quaternion_wxyz"], scalar_first=True),
                   row["opening_deg"])

    def anchor(self, index, source, offset):
        axis = self.rotation.as_matrix()[:, 0]
        return {"index": index, "source": source, "position_m": self.position.tolist(),
                "tip_m": (self.position + offset * axis).tolist(), "axis": axis.tolist(),
                "quaternion_wxyz": self.rotation.as_quat(scalar_first=True).tolist(), "opening_deg": self.opening}


def interpolate(a, b, fraction):
    direction = ((a.rotation.inv() * b.rotation).as_rotvec() * fraction)
    return Pose(a.position + fraction * (b.position - a.position), a.rotation * Rotation.from_rotvec(direction),
                a.opening + fraction * (b.opening - a.opening))


def pose_at(anchors, index, max_gap):
    pose, _ = sample_pose(anchors, [row["index"] for row in anchors], index, max_gap)
    if pose is None:
        return None
    position, quat, degrees = pose
    return Pose(np.asarray(position), Rotation.from_quat(quat, scalar_first=True), degrees)


class InstrumentGeometry:
    """Project the convex pieces of the same instrument model that MuJoCo replays. ``opening`` (degrees) is
    shared equally by the instrument's hinge joints; ``ring_sites`` name the finger-ring centres, if any."""

    def __init__(self, xml, opening_limit=0., ring_sites=()):
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        circles = np.arange(24) * np.pi / 12
        ring = np.column_stack((np.cos(circles), np.sin(circles)))
        self.vertices = []
        for kind, size, asset in zip(self.model.geom_type, self.model.geom_size, self.model.geom_dataid):
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                # Compiled vertices are in each geom's principal-axis frame.
                start = self.model.mesh_vertadr[asset]
                self.vertices.append(self.model.mesh_vert[start:start + self.model.mesh_vertnum[asset]])
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                z = np.repeat([-size[1], size[1]], len(ring))
                self.vertices.append(np.column_stack((np.tile(ring * size[0], (2, 1)), z)))
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                self.vertices.append(BOX * size)
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                ends = np.sign(CAPSULE_DIRECTIONS[:, 2:]) * [0., 0., size[1]]
                self.vertices.append(size[0] * CAPSULE_DIRECTIONS + ends)
            else:
                raise ValueError(f"Cannot project geom type {kind}")
        counts = [len(v) for v in self.vertices]
        self.geom_ids = np.repeat(np.arange(len(counts)), counts)
        self.splits = np.cumsum(counts)[:-1]
        self.vertices = np.concatenate(self.vertices)
        self.opening_limit = opening_limit
        self.ring_sites = [self.model.site(site).id for site in ring_sites]

    def world_vertices(self, pose):
        self.data.qpos[:3] = pose.position
        self.data.qpos[3:7] = pose.rotation.as_quat(scalar_first=True)
        if self.model.nq > 7:
            self.data.qpos[7:] = np.radians(pose.opening) / (self.model.nq - 7)
        mujoco.mj_kinematics(self.model, self.data)
        rotation = self.data.geom_xmat.reshape(-1, 3, 3)[self.geom_ids]
        return np.einsum("nij,nj->ni", rotation, self.vertices) + self.data.geom_xpos[self.geom_ids]

    def silhouette(self, camera, vertices, origin, scale, shape):
        out = np.zeros(shape, np.uint8)
        pixels = (camera.project(vertices) - origin) * scale
        polygons = np.split(np.rint(pixels * 16).astype(np.int32), self.splits)
        for polygon in polygons:
            cv2.fillConvexPoly(out, cv2.convexHull(polygon), 1, shift=4)
        return out.astype(bool)


class NeedleHolderGeometry(InstrumentGeometry):
    def __init__(self, spec: NeedleHolderSpec = NeedleHolderSpec()):
        super().__init__(needle_holder_mjcf(spec), spec.max_opening_deg, ("ring_a", "ring_b"))


def instrument_geometry(name, length_m=None):
    """Silhouette model of a replayed instrument: needle_holder, scissors, forceps, scalpel_handle (needs its length) or retractor."""
    if name == "needle_holder":
        return NeedleHolderGeometry()
    if name == "forceps":
        spec = ForcepsSpec()
        return InstrumentGeometry(forceps_mjcf(spec), spec.maximum_opening_deg)
    if name == "scalpel_handle":
        return InstrumentGeometry(scalpel_mjcf(length_m))
    if name == "scissors":
        return InstrumentGeometry(scissors_mjcf(), SCISSORS.max_opening_deg, ("ring_a", "ring_b"))
    if name == "retractor":
        return InstrumentGeometry(retractor_mjcf(length_m) if length_m else retractor_mjcf())
    raise ValueError(f"Unknown instrument {name}")


def edge(mask):
    return mask & ~cv2.erode(mask.astype(np.uint8), KERNEL).astype(bool)


def distance_to(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_3)


def ring_center(mask):
    """A visible complete ring has a hole. Ignore small holes in aliases and thin shanks."""
    outlines, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    holes = [line for line, (_, _, _, parent) in zip(outlines, hierarchy[0])
             if parent != -1 and 100 <= cv2.contourArea(line) and min(cv2.boundingRect(line)[2:]) >= 9]
    if not holes:
        return None
    moments = cv2.moments(max(holes, key=cv2.contourArea))
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


class MaskView:
    def __init__(self, camera, crop, mask, hands):
        # Retain enough margin for the largest admissible change in pose.
        y, x = np.nonzero(mask)
        padding = crop.get("padding_px", 86)
        bounds = np.array([x.min(), y.min(), x.max(), y.max()]) + [-padding, -padding, padding + 1, padding + 1]
        x0, y0, x1, y1 = np.clip(bounds, 0, np.tile(mask.shape[::-1], 2))
        region = np.s_[y0:y1, x0:x1]
        self.camera = camera
        self.scale = np.asarray(crop["scale"])
        self.origin = np.asarray(crop["origin"]) + [x0, y0] / self.scale
        self.region = region
        self.mask = mask[region]
        hands = hands[region]
        # Trust a positive instrument observation at the edge of a hand mask.
        # Leave the uncertainty band out of the contour distance on both masks.
        hand_interior = cv2.erode(hands.astype(np.uint8), KERNEL, iterations=2).astype(bool)
        tool_edge = cv2.dilate(self.mask.astype(np.uint8), KERNEL).astype(bool)
        self.occluded = hand_interior & ~tool_edge
        self.ignore_edge = cv2.dilate(self.occluded.astype(np.uint8), KERNEL).astype(bool)
        self.boundary = edge(self.mask) & ~self.ignore_edge
        self.distance = distance_to(self.boundary)
        self.normalized_scale = 1000 / (camera.focal * float(np.mean(self.scale)))
        self.ring_center = ring_center(self.mask)

    def render(self, model, vertices, *, visible=True):
        silhouette = model.silhouette(self.camera, vertices, self.origin, self.scale, self.mask.shape)
        return silhouette & ~self.occluded if visible else silhouette

    def measure(self, silhouette, *, limit=np.inf):
        intersection = (silhouette & self.mask).sum()
        union = (silhouette | self.mask).sum()
        iou = float(intersection / max(1, union))
        boundary = edge(silhouette) & ~self.ignore_edge
        if not boundary.any() or not self.boundary.any():
            return iou, float(min(limit, 100.))
        forward = self.distance[boundary] * self.normalized_scale
        backward = distance_to(boundary)[self.boundary] * self.normalized_scale
        chamfer = (np.minimum(forward, limit).mean() + np.minimum(backward, limit).mean()) / 2
        return iou, float(chamfer)


def cost(views, model, pose):
    vertices = model.world_vertices(pose)
    scores = [view.measure(view.render(model, vertices), limit=45.) for view in views]
    return float(np.mean([1. - iou + .035 * boundary for iou, boundary in scores]))


def huber(n):
    return np.where(n < 1., .5 * n * n, n - .5)


def temporal_penalty(pose, prior, rotation_weight, position_weight):
    """Robust distance to a pose predicted from the neighbouring frames: 10 degrees and 5 mm are one unit."""
    angle = np.degrees(np.linalg.norm((prior.rotation.inv() * pose.rotation).as_rotvec()))
    distance = 1000 * np.linalg.norm(pose.position - prior.position)
    return float(rotation_weight * huber(angle / 10.) + position_weight * huber(distance / 5.))


def fit_pose(model, views, seed, prior=None, rotation_weight=0., position_weight=0., local=False):
    """Fit one frame from ``seed``. ``prior`` adds ``temporal_penalty``; ``local`` refines near the seed only
    (no ring or roll restarts), for the temporal passes over an already fitted trajectory."""
    # Use mm and degrees so Powell's coordinate steps have a physical scale.
    def decode(params):
        rotation = seed.rotation * Rotation.from_rotvec(np.radians(params[3:6]))
        return Pose(seed.position + .001 * params[:3], rotation, float(params[6]))

    start = np.r_[np.zeros(6), seed.opening]
    if local:
        bounds = [(-15, 15)] * 3 + [(-30, 30)] * 3 + [(max(0, seed.opening - 8), min(model.opening_limit, seed.opening + 8))]
    else:
        bounds = [(-65, 65)] * 3 + [(-125, 125), (-70, 70), (-70, 70), (0, model.opening_limit)]
    ring_views = [view for view in views if view.ring_center is not None]
    if len({view.camera.name for view in ring_views}) < 2 or local or not model.ring_sites:
        ring_views = []

    def ring_residuals():
        sites = model.data.site_xpos[model.ring_sites]
        return np.stack([((view.camera.project(sites) - view.origin) * view.scale - view.ring_center)
                         * view.normalized_scale for view in ring_views])

    def objective(params):
        pose = decode(params)
        displacement = np.linalg.norm(params[:3]) / 38
        angle = np.linalg.norm(params[3:6] / [55, 33, 33])
        opening = abs(params[6] - start[6]) / 12
        value = cost(views, model, pose) + .04 * displacement + .065 * angle + .05 * opening
        if ring_views:
            ring_distance = np.linalg.norm(ring_residuals(), axis=-1)
            value += .021 * float(np.minimum(ring_distance, 45.).mean(axis=0).min())
        if prior is not None:
            value += temporal_penalty(pose, prior, rotation_weight, position_weight)
        return value

    initial = objective(start)
    options = ({"maxfev": 220, "maxiter": 6, "xtol": .16, "ftol": .002} if local
               else {"maxfev": 320, "maxiter": 8, "xtol": .16, "ftol": .004})
    result = minimize(objective, start, method="Powell", bounds=bounds, options=options)
    candidates = [(initial, start), (float(result.fun), result.x)]
    if ring_views:
        low, high = np.asarray(bounds).T
        for side, roll in ((0, -65.), (1, 65.)):
            def ring_seed(params):
                model.world_vertices(decode(params))
                return np.r_[ring_residuals()[:, side].ravel(), .11 * params[:3], .07 * params[3:6]]

            guess = start.copy()
            guess[3], guess[6] = roll, 18.
            seed_fit = least_squares(ring_seed, guess, bounds=(low, high), max_nfev=45, loss="soft_l1")
            retry = minimize(objective, seed_fit.x, method="Powell", bounds=bounds,
                             options={"maxfev": 390, "maxiter": 9, "xtol": .14, "ftol": .003})
            candidates.append((float(retry.fun), retry.x))
    elif result.fun > 1.1 and not local:
        # A bad roll prior may hide the rings behind the same fingers in every view.
        shifted = result.x.copy()
        shifted[3] = np.clip(shifted[3] + (-42 if shifted[3] > 0 else 42), -90, 90)
        retry = minimize(objective, shifted, method="Powell", bounds=bounds,
                         options={"maxfev": 245, "maxiter": 5, "xtol": .20, "ftol": .006})
        candidates.append((float(retry.fun), retry.x))
    _, parameters = min(candidates, key=lambda item: item[0])
    pose = decode(parameters)
    vertices = model.world_vertices(pose)
    overlaps = [view.measure(view.render(model, vertices), limit=45.)[0] for view in views]
    usable = len({view.camera.name for view, iou in zip(views, overlaps) if iou >= .18}) >= 2
    return pose, usable


def load_views(session, crops, directory):
    observations = {}
    for camera, crop in crops.items():
        with np.load(directory / f"{camera}-hands.npz", allow_pickle=False) as masks:
            hands = {int(k): m.astype(bool) for k, m in masks.items()}
        with np.load(directory / f"{camera}-needle_holder.npz", allow_pickle=False) as masks:
            for key, mask in masks.items():
                index = int(key)
                if not 40 <= mask.sum() <= mask.size * .065 or index not in hands:
                    continue
                if mask.shape != hands[index].shape:
                    raise ValueError(f"Mismatched hand and tool mask shapes for {camera}, frame {index}")
                frame_crop = crop.get("frame_crops", {}).get(f"{index:04d}", crop)
                view = MaskView(session.cameras[camera], frame_crop, mask.astype(bool), hands[index])
                observations.setdefault(index, {})[camera] = view
    return observations


def measure_pose(model, view, pose):
    if pose is None:
        return {"iou": 0., "contour_px_at_focal_1000": None}
    iou, chamfer = view.measure(view.render(model, model.world_vertices(pose)))
    return {"iou": iou, "contour_px_at_focal_1000": chamfer}
