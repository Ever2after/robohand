"""Metric geometry in the recording's board frame; image coordinates are pixels."""
from __future__ import annotations

from dataclasses import dataclass
import itertools

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def transform(points, matrix):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def se3(vector):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(vector[:3]).as_matrix()
    result[:3, 3] = vector[3:]
    return result


def pose_vector(matrix):
    return np.r_[Rotation.from_matrix(matrix[:3, :3]).as_rotvec(), matrix[:3, 3]]


@dataclass
class Camera:
    key: str
    intrinsics: dict
    world_from_camera: np.ndarray
    rays: np.ndarray

    @property
    def camera_from_world(self):
        return np.linalg.inv(self.world_from_camera)

    @property
    def K(self):
        d = self.intrinsics
        return np.array([[d['fx'], 0, d['ppx']], [0, d['fy'], d['ppy']], [0, 0, 1.]])

    def project(self, world):
        xyz = transform(world, self.camera_from_world)
        xy = xyz[:, :2] / np.maximum(xyz[:, 2:3], 1e-8)
        x, y = xy.T
        model = self.intrinsics.get('model', 'none').split('.')[-1]
        k = self.intrinsics.get('coeffs', [0.]*5)
        if model != 'none' and np.any(k):
            r2 = x*x+y*y
            radial = 1+k[0]*r2+k[1]*r2**2+k[4]*r2**3
            if model == 'inverse_brown_conrady':
                # librealsense applies tangential distortion after radial scaling.
                xq, yq = x*radial, y*radial
                xd = xq+2*k[2]*xq*yq+k[3]*(r2+2*xq*xq)
                yd = yq+2*k[3]*xq*yq+k[2]*(r2+2*yq*yq)
            elif model == 'brown_conrady':
                xd = x*radial+2*k[2]*x*y+k[3]*(r2+2*x*x)
                yd = y*radial+2*k[3]*x*y+k[2]*(r2+2*y*y)
            else:
                raise ValueError(f'Unsupported projection distortion: {model}')
            x, y = xd, yd
        return np.column_stack((x*self.intrinsics['fx']+self.intrinsics['ppx'],
                                y*self.intrinsics['fy']+self.intrinsics['ppy'])), xyz[:, 2]

    def unproject(self, pixels, depth):
        pixels = np.asarray(pixels, np.float32).reshape(-1, 2)
        rays = cv2.remap(self.rays, pixels[:, 0:1], pixels[:, 1:2],
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)
        return transform(rays*np.asarray(depth).reshape(-1, 1), self.world_from_camera)

    def cloud(self, depth, mask, stride=2, far=2.):
        valid = mask.astype(bool) & (depth > .02) & (depth < far) & np.isfinite(depth)
        grid = np.zeros_like(valid)
        grid[::stride, ::stride] = True
        ys, xs = np.nonzero(valid & grid)
        xyz = self.rays[ys, xs]*depth[ys, xs, None]
        return transform(xyz, self.world_from_camera), np.column_stack((xs, ys))


def triangulate(cameras, keypoints, max_error_px=8.):
    """Robust pair hypotheses + all-inlier DLT; accepts missing/occluded views.

    keypoints[camera] = (J, 3), last column is confidence. Returns XYZ and
    per-joint validity. A single visible view never creates a 3D measurement.
    """
    count = next(iter(keypoints.values())).shape[0]
    result = np.full((count, 3), np.nan)
    confidence = np.zeros(count)
    for joint in range(count):
        observations = []
        for key, data in keypoints.items():
            u, v, weight = data[joint]
            if weight <= .1 or not np.isfinite([u, v, weight]).all():
                continue
            c = cameras[key]
            ray_world = c.unproject([[u, v]], [1])[0]
            ray = transform(ray_world[None], c.camera_from_world)[0]
            observations.append((c, ray[:2]/ray[2], float(weight), np.array([u, v])))
        if len(observations) < 2:
            continue

        def dlt(rows):
            a = []
            for c, xy, weight, _ in rows:
                p = c.camera_from_world[:3]
                a.extend((np.sqrt(weight)*(xy[0]*p[2]-p[0]), np.sqrt(weight)*(xy[1]*p[2]-p[1])))
            _, _, vh = np.linalg.svd(a)
            return vh[-1, :3]/vh[-1, 3]

        best = []
        for pair in itertools.combinations(observations, 2):
            candidate = dlt(pair)
            inliers = []
            for obs in observations:
                uv, z = obs[0].project(candidate[None])
                if z[0] > 0 and np.linalg.norm(uv[0]-obs[3]) < max_error_px:
                    inliers.append(obs)
            if len(inliers) > len(best):
                best = inliers
        if len(best) >= 2:
            result[joint] = dlt(best)
            confidence[joint] = np.mean([row[2] for row in best])
    return result, confidence


def rigid_alignment(source, target, weights=None):
    weights = np.ones(len(source)) if weights is None else np.asarray(weights)
    weights = weights/weights.sum()
    a, b = np.sum(source*weights[:, None], axis=0), np.sum(target*weights[:, None], axis=0)
    u, _, vh = np.linalg.svd((source-a).T @ ((target-b)*weights[:, None]))
    rotation = vh.T @ np.diag([1, 1, np.linalg.det(vh.T @ u.T)]) @ u.T
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, b-rotation@a
    return matrix


def icp(source, target, initial=None, iterations=25, max_distance=.04):
    if min(len(source), len(target)) < 6:
        raise ValueError('At least six depth points are required for metric alignment')
    matrix = np.eye(4) if initial is None else initial.copy()
    tree = cKDTree(target)
    for _ in range(iterations):
        posed = transform(source, matrix)
        distances, indices = tree.query(posed, workers=1)
        threshold = min(max_distance, np.percentile(distances, 80))
        valid = distances <= threshold
        if valid.sum() < 6:
            break
        delta = rigid_alignment(posed[valid], target[indices[valid]])
        matrix = delta @ matrix
        if np.linalg.norm(delta-np.eye(4)) < 1e-6:
            break
    distances, _ = tree.query(transform(source, matrix))
    return matrix, float(np.median(distances))


def fit_rgb_pose(cameras, correspondences, initial, previous=None):
    """One shared SE(3), jointly optimized against all calibrated RGB views.

    correspondences[key] = (object XYZ in meters, observed image UV, confidence).
    RANSAC belongs in the feature matcher; robust Huber loss rejects leftovers.
    Depth is used for metric initialization, not as a replacement for this RGB fit.
    """
    usable = {k: v for k, v in correspondences.items() if len(v[0]) >= 3}
    total = sum(len(v[0]) for v in usable.values())
    if len(usable) < 2 or total < 8:
        return initial, {'status': 'insufficient_rgb_views', 'rgb_views': len(usable), 'matches': total}

    def residual(vector, with_prior=True):
        matrix = se3(vector)
        errors = []
        for key, (xyz, uv, weight) in usable.items():
            projected, z = cameras[key].project(transform(xyz, matrix))
            error = (projected-uv)*np.sqrt(weight[:, None])
            error[z <= .005] = 1000
            errors.extend(error.ravel())
        if previous is not None and with_prior:
            delta = pose_vector(np.linalg.inv(previous) @ matrix)
            errors.extend(delta * [1, 1, 1, 10, 10, 10])
        return np.asarray(errors)

    solution = least_squares(residual, pose_vector(initial), loss='huber', f_scale=3.,
                             x_scale='jac', max_nfev=80)
    matrix = se3(solution.x)
    error = residual(solution.x, False).reshape(-1, 2)
    return matrix, {'status': 'rgb_fitted' if solution.success else 'rgb_iteration_limit',
                    'rgb_views': len(usable), 'matches': total,
                    'reprojection_rmse_px': float(np.sqrt(np.mean(np.sum(error**2, axis=1))))}
