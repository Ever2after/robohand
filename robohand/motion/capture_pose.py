"""Appearance and articulation cues for meshes generated from off-line photos."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .add_tool import silhouette_axis
from .geometry import transform
from .objects import Mesh, masked_cloud
from .surface_fit import SurfaceFit, raster_correspondences, refine_object


MIN_VIEW_OVERLAP = .16


def rotate_pose(pose, axis, angle):
    hypothesis = pose.copy()
    hypothesis[:3, :3] = Rotation.from_rotvec(axis*np.radians(angle)).as_matrix() @ pose[:3, :3]
    return hypothesis


def temporal_cost(pose, expected):
    angle = Rotation.from_matrix(pose[:3, :3] @ expected[:3, :3].T).magnitude()
    distance = np.linalg.norm(pose[:3, 3]-expected[:3, 3])
    return .065*angle + .055*min(distance/.045, 2.)


def feature_cost(pose, matches, cameras):
    errors = []
    for key, (points, measured, _) in matches.items():
        projected, _ = cameras[key].project(transform(points, pose))
        errors.append(np.minimum(np.linalg.norm(projected-measured, axis=1)/18, 2.).mean())
    return .16*np.mean(errors) if errors else 0.


class PadTexture:
    """Rank half-turns from the asymmetric grooves visible in the RGB cameras."""

    def __init__(self, mesh, views, masks):
        self.mesh = mesh
        self.gray = mesh.colors[:, :3].astype(np.float32).mean(axis=1)
        self.views = [(view['camera'], masks[key][::2, ::2], self.highpass(view['rgb'][::2, ::2].mean(axis=2)))
                      for key, view in views.items() if masks[key].sum() >= 80]

    @staticmethod
    def highpass(image):
        return image-cv2.GaussianBlur(image, (0, 0), 1.5)

    def score(self, pose):
        vertices = transform(self.mesh.vertices, pose)
        values = []
        for camera, mask, observed in self.views:
            uv, z = camera.project(vertices)
            _, triangles, weights = raster_correspondences(uv/2, z, self.mesh.faces, *mask.shape)
            rendered = triangles >= 0
            inside = cv2.erode((rendered & mask).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            if inside.sum() < 80:
                continue
            image = np.zeros(mask.shape, np.float32)
            image[rendered] = (self.gray[self.mesh.faces[triangles[rendered]]]*weights[rendered]).sum(axis=1)
            predicted = self.highpass(image)[inside]
            actual = observed[inside]
            predicted -= predicted.mean()
            actual -= actual.mean()
            norm = np.linalg.norm(predicted)*np.linalg.norm(actual)
            if norm > 1e-6:
                values.append(float(np.dot(predicted, actual)/norm))
        return float(np.mean(values)) if values else 0.


class NeedleHolderProfile:
    """Approximate the signed shaft axis and the opening of the two handles."""

    def __init__(self, mesh):
        self.mesh = mesh
        _, self.basis = np.linalg.eigh(np.cov(mesh.vertices.T))
        coordinates = mesh.vertices @ self.basis
        limits = np.quantile(coordinates[:, 2], [.2, .8])
        low, high = coordinates[:, 2] < limits[0], coordinates[:, 2] > limits[1]
        if np.ptp(coordinates[low, 1]) > np.ptp(coordinates[high, 1]):
            self.basis[:, 2] *= -1
            low, high = high, low
        if np.linalg.det(self.basis) < 0:
            self.basis[:, 0] *= -1
        self.tip = np.median(mesh.vertices[low], axis=0)
        self.handles = np.median(mesh.vertices[high], axis=0)
        self.coordinates = mesh.vertices @ self.basis
        length = self.coordinates[:, 2]
        self.length = np.ptp(length)
        self.pivot = length.min()+.52*self.length
        at_pivot = np.abs(length-self.pivot) < .08*self.length
        self.centerline = float(np.median(self.coordinates[at_pivot, 1])) if at_pivot.any() else 0.

    def model_at(self, degrees):
        vertices = self.coordinates.copy()
        across = vertices[:, 1]-self.centerline
        along = vertices[:, 2]-self.pivot
        # Blend at the junction and apply the opening to the handle side of a fused mesh.
        angle = np.radians(degrees)*np.tanh(across/.0015)*np.clip(along/(.10*self.length), 0., 1.)
        vertices[:, 1] = self.centerline+np.cos(angle)*across+np.sin(angle)*along
        vertices[:, 2] = self.pivot+np.cos(angle)*along-np.sin(angle)*across
        return Mesh(vertices @ self.basis.T, self.mesh.faces, self.mesh.colors, self.mesh.source)

    def aligned_pose(self, source, source_pose):
        pose = np.eye(4)
        pose[:3, :3] = source_pose[:3, :3] @ source.basis @ self.basis.T
        # Align the visible shaft rather than the centroid of possibly occluded rings.
        pose[:3, 3] = transform(source.tip, source_pose)-pose[:3, :3] @ self.tip
        return pose

    def direction_cost(self, pose, wrist):
        if wrist is None:
            return 0.
        tip, handles = transform(np.array([self.tip, self.handles]), pose)
        distance_margin = np.linalg.norm(tip-wrist)-np.linalg.norm(handles-wrist)
        return 1.5*max(0., .012-distance_margin)/.05


def fit_needle_holder(profile, views, depth, masks, seeds, previous, opening, wrist):
    """Search roll, signed direction, and a bounded opening before full-resolution fitting."""
    longitudinal = profile.basis[:, 2]
    candidates = []
    for seed in seeds:
        shaft = seed[:3, :3] @ longitudinal
        candidates.extend(rotate_pose(seed, shaft, angle) for angle in (0, -45, 45, -90, 90, 180))
        candidates.append(rotate_pose(seed, seed[:3, :3] @ profile.basis[:, 0], 180))
    axis_seed = silhouette_axis(views, masks, seeds[0], longitudinal)
    direction = axis_seed[:3, :3] @ longitudinal
    for offset in (-.027, -.014, 0., .014, .027):
        shifted = axis_seed.copy()
        shifted[:3, 3] += offset*direction
        candidates.extend(rotate_pose(shifted, direction, roll) for roll in (0, -45, 45))
    try:
        center = np.median(masked_cloud(depth, masks, stride=1), axis=0)
        centered = axis_seed.copy()
        centered[:3, 3] += np.clip((center-centered[:3, 3]) @ direction, -.04, .04)*direction
        candidates.append(centered)
    except ValueError:
        pass

    def pose_cost(pose):
        return profile.direction_cost(pose, wrist) + (.7*temporal_cost(pose, previous) if previous is not None else 0.)

    # Coarse search is cheap. Refine the best seed for each opening on full-resolution masks.
    coarse = SurfaceFit(depth, masks, stride=2, min_pixels=80, depth_weight=11., two_view_iou=MIN_VIEW_OVERLAP)
    full = SurfaceFit(depth, masks, stride=1, min_pixels=80, depth_weight=11., two_view_iou=MIN_VIEW_OVERLAP)
    ranked = []
    for degrees in sorted({-28., -21., -14., -7., 0., 7., opening}):
        mesh = profile.model_at(degrees)
        coarse_seeds = sorted(candidates, key=lambda pose: coarse.score(transform(mesh.vertices, pose), mesh.faces)+pose_cost(pose))
        priors = .0015*abs(degrees-opening) if previous is not None else 0.
        starts = 3 if len(full.views) == 2 else 2
        _, fitted, quality = refine_object(full, mesh, coarse_seeds[:4], {}, {},
                                           starts=starts, iterations=7, pose_cost=pose_cost)
        ranked.append((quality['fit_cost']+priors, mesh, fitted, degrees, quality))
    _, mesh, pose, degrees, quality = min(ranked, key=lambda item: item[0])
    return mesh, pose, {**quality, 'handle_opening_delta_deg': degrees}
