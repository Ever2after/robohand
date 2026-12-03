"""Object assets, metric initialization, and calibrated multi-view RGB pose fitting."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import fit_rgb_pose, icp, transform


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    source: str

    def save(self, path):
        np.savez_compressed(path, vertices=self.vertices.astype(np.float32),
                            faces=self.faces.astype(np.int32), colors=self.colors.astype(np.uint8),
                            source=np.array(self.source))

    def simplified(self, face_limit=10000):
        if len(self.faces) <= face_limit:
            return self
        import trimesh

        mesh = trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)
        simplified = mesh.simplify_quadric_decimation(face_count=face_limit)
        vertices = np.asarray(simplified.vertices)
        _, nearest = cKDTree(self.vertices).query(vertices)
        return Mesh(vertices, np.asarray(simplified.faces), self.colors[nearest], self.source)

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as data:
                return cls(data['vertices'], data['faces'], data['colors'], str(data['source']))
        import trimesh
        model = trimesh.load(path, force='mesh', process=False)
        visual = model.visual.to_color() if hasattr(model.visual, 'to_color') else model.visual
        colors = np.asarray(visual.vertex_colors)[:, :3]
        return cls(np.asarray(model.vertices), np.asarray(model.faces), colors, 'imported_mesh')


def masked_cloud(views, masks, stride=2):
    points = []
    for key, view in views.items():
        mask = cv2.erode(masks[key].astype(np.uint8), np.ones((3, 3), np.uint8))
        xyz, _ = view['camera'].cloud(view['depth'], mask, stride=stride)
        if len(xyz):
            points.append(xyz)
    if not points:
        raise ValueError('Object masks contain no valid metric depth')
    cloud = np.concatenate(points)
    if len(cloud) < 12:
        raise ValueError('Too few depth samples to determine object scale/pose')
    # Reject isolated depth outliers; preserve partial surfaces and thin objects.
    if len(cloud) > 24:
        distance, _ = cKDTree(cloud).query(cloud, k=6)
        cloud = cloud[distance[:, -1] < max(.01, np.percentile(distance[:, -1], 95))]
    return cloud


def initialize_generated_mesh(mesh, cloud, seed=42):
    """Resolve generator units with one positive, fixed scale and proper rotations."""
    rng = np.random.default_rng(seed)
    source = mesh.vertices[rng.choice(len(mesh.vertices), min(len(mesh.vertices), 1500), replace=False)]
    center = np.median(source, axis=0)
    source = source-center
    target_center = np.median(cloud, axis=0)
    _, source_axes = np.linalg.eigh(np.cov(source.T))
    _, target_axes = np.linalg.eigh(np.cov(cloud.T))
    source_axes_points, target_axes_points = source @ source_axes, (cloud-target_center) @ target_axes
    source_extent = np.linalg.norm(np.percentile(source_axes_points, 95, axis=0)-np.percentile(source_axes_points, 5, axis=0))
    target_extent = np.linalg.norm(np.percentile(target_axes_points, 95, axis=0)-np.percentile(target_axes_points, 5, axis=0))
    if min(source_extent, target_extent) < 1e-6:
        raise ValueError('Degenerate object geometry')
    scale = float(target_extent/source_extent)
    source *= scale
    hypotheses = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            rotation = target_axes[:, permutation] @ np.diag(signs) @ source_axes.T
            if np.linalg.det(rotation) < .99:
                continue
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = rotation, target_center
            distances, _ = cKDTree(cloud).query(transform(source, matrix))
            hypotheses.append((float(np.percentile(distances, 60)), matrix))
    best = None
    for _, matrix in sorted(hypotheses, key=lambda row: row[0])[:4]:
        fitted, error = icp(source, cloud, matrix, max_distance=max(.02, target_extent*.3))
        if best is None or error < best[0]:
            best = error, fitted
    canonical = Mesh((mesh.vertices-center)*scale, mesh.faces, mesh.colors, mesh.source)
    return canonical, best[1], {'generator_to_meters_scale': scale, 'initial_depth_median_mm': best[0]*1000}


def fit_depth_pose(mesh, cloud, initial, previous, max_error_m=.025):
    """Use measured depth to recover from lost RGB tracking or a large translation."""
    sample = mesh.vertices[::max(1, len(mesh.vertices)//1500)]
    recentered = previous.copy()
    recentered[:3, 3] += np.median(cloud, axis=0)-np.median(transform(sample, previous), axis=0)
    candidates = [initial, previous, recentered]
    observed = cloud[::max(1, len(cloud)//3500)]
    results = []
    for guess in candidates:
        pose, median = icp(sample, cloud, guess, max_distance=.04)
        distances, _ = cKDTree(transform(sample, pose)).query(observed)
        score = median + np.percentile(distances, 60)
        results.append((score, median, pose))
    score, median, pose = min(results, key=lambda item: item[0])
    quality = {'depth_median_mm': median*1000, 'depth_bidirectional_error_mm': float(score*1000)}
    if median > max_error_m or score > 2*max_error_m:
        return None, {**quality, 'status': 'insufficient_pose_evidence'}
    return pose, {**quality, 'status': 'depth_fallback_low_rgb_confidence'}


class RGBFeatureTracker:
    """Anchor SIFT features to metric object points; fit one pose to all RGB views."""
    def __init__(self, reference_views, masks, reference_pose):
        self.sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=.015)
        self.references = {}
        inverse = np.linalg.inv(reference_pose)
        for key, view in reference_views.items():
            image = cv2.cvtColor(view['rgb'], cv2.COLOR_RGB2GRAY)
            mask = (masks[key].astype(np.uint8)*255)
            keypoints, descriptors = self.sift.detectAndCompute(image, mask)
            if descriptors is None:
                continue
            uv = np.asarray([p.pt for p in keypoints])
            xy = np.rint(uv).astype(int)
            z = view['depth'][xy[:, 1], xy[:, 0]]
            valid = (z > .02) & (z < 2.)
            xyz = view['camera'].unproject(uv[valid], z[valid])
            self.references[key] = (transform(xyz, inverse), descriptors[valid])

    def match(self, views, masks):
        correspondences = {}
        proposals = []
        for key, (xyz, reference) in self.references.items():
            view = views[key]
            points, descriptors = self.sift.detectAndCompute(
                cv2.cvtColor(view['rgb'], cv2.COLOR_RGB2GRAY), masks[key].astype(np.uint8)*255)
            if descriptors is None or len(descriptors) < 2 or len(reference) < 4:
                continue
            matches = cv2.BFMatcher().knnMatch(reference, descriptors, k=2)
            good = [a for pair in matches if len(pair) == 2 for a, b in [pair] if a.distance < .75*b.distance]
            # One-to-one descriptor assignment prevents duplicates from dominating the fit.
            unique = {}
            for match in sorted(good, key=lambda m: m.distance):
                unique.setdefault(match.trainIdx, match)
            good = list(unique.values())
            if len(good) < 6:
                continue
            object_points = xyz[[m.queryIdx for m in good]].astype(np.float64)
            uv = np.array([points[m.trainIdx].pt for m in good], dtype=np.float64)
            camera = view['camera']
            ok, rotation, translation, inliers = cv2.solvePnPRansac(
                object_points, uv, camera.K, np.asarray(camera.intrinsics.get('coeffs', [0.]*5)),
                iterationsCount=150, reprojectionError=6., confidence=.995,
                flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers) < 4:
                continue
            selected = inliers.ravel()
            correspondences[key] = (object_points[selected], uv[selected], np.ones(len(selected)))
            camera_from_object = np.eye(4)
            camera_from_object[:3, :3] = cv2.Rodrigues(rotation)[0]
            camera_from_object[:3, 3] = translation.ravel()
            proposals.append((len(selected), camera.world_from_camera @ camera_from_object))
        return correspondences, max(proposals, key=lambda item: item[0])[1] if proposals else None

    def fit(self, views, masks, previous):
        correspondences, proposal = self.match(views, masks)
        cameras = {key: view['camera'] for key, view in views.items()}
        pose, quality = fit_rgb_pose(cameras, correspondences, proposal if proposal is not None else previous, previous)
        return pose, quality, correspondences
