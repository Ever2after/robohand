"""Visibility-aware silhouette and metric depth correspondences for mesh fitting."""
from dataclasses import dataclass

import cv2
from numba import njit
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import se3, transform


@njit(cache=True)
def raster_correspondences(uv, z, faces, height, width):
    depth = np.full((height, width), np.inf, np.float32)
    triangles = np.full((height, width), -1, np.int32)
    barycentric = np.zeros((height, width, 3), np.float32)
    for index, (i, j, k) in enumerate(faces):
        if min(z[i], z[j], z[k]) <= .005:
            continue
        x0, y0 = uv[i]
        x1, y1 = uv[j]
        x2, y2 = uv[k]
        denominator = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(denominator) < 1e-8:
            continue
        for y in range(max(0, int(np.ceil(min(y0, y1, y2)))), min(height, int(np.floor(max(y0, y1, y2)))+1)):
            for x in range(max(0, int(np.ceil(min(x0, x1, x2)))), min(width, int(np.floor(max(x0, x1, x2)))+1)):
                a = ((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/denominator
                b = ((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/denominator
                c = 1-a-b
                if min(a, b, c) < -1e-6:
                    continue
                distance = 1/(a/z[i]+b/z[j]+c/z[k])
                if distance < depth[y, x]:
                    depth[y, x] = distance
                    triangles[y, x] = index
                    barycentric[y, x, 0] = a*distance/z[i]
                    barycentric[y, x, 1] = b*distance/z[j]
                    barycentric[y, x, 2] = c*distance/z[k]
    return depth, triangles, barycentric


def edge(mask):
    return mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def pixel_samples(mask, maximum):
    y, x = np.nonzero(mask)
    keep = np.linspace(0, len(y)-1, min(maximum, len(y)), dtype=int)
    return y[keep], x[keep]


@dataclass
class SurfacePairs:
    camera: object
    vertices: np.ndarray
    weights: np.ndarray
    observed: np.ndarray
    kind: str

    def points(self, vertices):
        return (vertices[self.vertices]*self.weights[..., None]).sum(axis=1)


class SurfaceView:
    def __init__(self, view, mask, stride=2, depth_weight=16.):
        self.camera = view['camera']
        self.stride = stride
        self.depth_weight = depth_weight
        self.mask = mask[::stride, ::stride].astype(bool)
        self.depth = view['depth'][::stride, ::stride]
        self.valid = (self.depth > .02) & (self.depth < 2.) & np.isfinite(self.depth)
        self.interior = cv2.erode(self.mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if self.interior.sum() < .08*self.mask.sum():
            self.interior = self.mask
        self.edge = edge(self.mask)
        self.nearest = distance_transform_edt(~self.edge, return_distances=False, return_indices=True)

    def render(self, vertices, faces):
        uv, z = self.camera.project(vertices)
        depth, triangles, weights = raster_correspondences(uv/self.stride, z, faces, *self.mask.shape)
        drawn = triangles >= 0
        occluded = drawn & ~self.mask & self.valid & (depth > self.depth+.014)
        return depth, triangles, weights, drawn & ~occluded, occluded

    def measure(self, vertices, faces):
        depth, _, _, visible, _ = self.render(vertices, faces)
        overlap = visible & self.mask
        iou = overlap.sum()/max(1, (visible | self.mask).sum())
        valid = overlap & self.valid
        metric = np.minimum(np.abs(depth[valid]-self.depth[valid]), .04).mean() if valid.any() else .04
        return 1-iou + self.depth_weight*metric, iou

    def pairs(self, vertices, faces, hand=False):
        depth, triangles, weights, visible, occluded = self.render(vertices, faces)
        if hand and (visible & self.mask).sum() < .24*max(1, (visible | self.mask).sum()):
            return []  # side swaps and poorly segmented views are handled by the other cameras
        results = []
        valid = visible & self.interior & self.valid & (np.abs(depth-self.depth) < .065)
        y, x = pixel_samples(valid, 180)
        if len(y):
            results.append(SurfacePairs(self.camera, faces[triangles[y, x]], weights[y, x], self.depth[y, x], 'depth'))

        # Ignore the silhouette edge introduced by foreground occlusion in the renderer.
        rim = edge(visible) & ~cv2.dilate(occluded.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if rim.any() and self.edge.any():
            y, x = pixel_samples(rim, 100)
            q = self.nearest[:, y, x].T
            source = np.column_stack((y, x))
            # The inverse term also pulls an undersized model toward its observed outline.
            a_y, a_x = pixel_samples(self.edge, 100)
            measured = np.column_stack((a_y, a_x))
            _, nearest = cKDTree(source).query(measured)
            source, q = np.concatenate((source, source[nearest])), np.concatenate((q, measured))
            keep = np.linalg.norm(source-q, axis=1)*self.stride < (30 if hand else 50)
            y, x = source[keep].T
            if len(y):
                results.append(SurfacePairs(self.camera, faces[triangles[y, x]], weights[y, x],
                                            q[keep, ::-1]*self.stride, 'outline'))
        return results


class SurfaceFit:
    def __init__(self, views, masks, *, stride=2, min_pixels=100, depth_weight=16., two_view_iou=None):
        self.views = [SurfaceView(view, masks[key], stride, depth_weight) for key, view in views.items()
                      if masks[key].sum() >= min_pixels]
        self.depth_weight = depth_weight
        self.two_view_iou = two_view_iou

    def score(self, vertices, faces):
        if not self.views:
            return 100.
        costs, overlap = zip(*(view.measure(vertices, faces) for view in self.views))
        score = float(np.mean(costs))
        if self.two_view_iou is not None and len(overlap) >= 2:
            # A single strong view can hide a badly shifted thin object in another view.
            second_view = sorted(overlap, reverse=True)[1]
            desired = self.two_view_iou+.04
            score += 1.6*max(0., desired-second_view)
            score += .8*max(0., desired-min(overlap))
            if second_view < self.two_view_iou:
                score += .12
        return score

    def pairs(self, vertices, faces, hand=False):
        return [pair for view in self.views for pair in view.pairs(vertices, faces, hand)]


def refine_object(surface, mesh, seeds, matches, cameras, *, fit_shape=False, fit_scale=False,
                  yaw_axis=None, starts=None, iterations=None, pose_cost=None, match_weight=.22):
    """Alternate rendered RGB-D correspondences and local rigid least squares."""
    vertices, faces = mesh.vertices, mesh.faces
    axes = np.linalg.eigh(np.cov(vertices.T))[1] if fit_shape else None
    scale_count = 3 if fit_shape else int(fit_scale)

    def score(model, pose):
        cost = surface.score(transform(model, pose), faces)
        return cost + pose_cost(pose) if pose_cost is not None else cost

    def scaled(points, scales):
        if fit_shape:
            return ((points @ axes)*np.exp(scales)) @ axes.T
        return points*np.exp(scales[0]) if fit_scale else points
    candidates = list(seeds)
    if yaw_axis is not None:
        for angle in (-90, -60, -40, -25, -12, 12, 25, 40, 60, 90, 180):
            hypothesis = seeds[0].copy()
            hypothesis[:3, :3] = Rotation.from_rotvec(yaw_axis*np.radians(angle)).as_matrix() @ hypothesis[:3, :3]
            candidates.append(hypothesis)
    scored = sorted(((score(vertices, pose), pose) for pose in candidates), key=lambda row: row[0])
    best_score, best_pose, best_model, best_scale = scored[0][0], scored[0][1], vertices, np.ones(3)
    initial_score = score(vertices, seeds[0])
    for _, pose in scored[:starts if starts is not None else (3 if scale_count else 1)]:
        scales = np.zeros(scale_count)
        for _ in range(iterations if iterations is not None else (10 if scale_count else 7)):
            model = scaled(vertices, scales)
            pairs = surface.pairs(transform(model, pose), faces)
            if not pairs:
                break
            local = [pair.points(vertices) for pair in pairs]

            def residual(delta):
                current = se3(delta[:6])
                current[:3, :3] = current[:3, :3] @ pose[:3, :3]
                current[:3, 3] += pose[:3, 3]
                values = []
                for pair, points in zip(pairs, local):
                    points = scaled(points, delta[6:])
                    uv, depth = pair.camera.project(transform(points, current))
                    difference = ((depth-pair.observed)/.007*np.sqrt(surface.depth_weight/16.) if pair.kind == 'depth' else
                                  (uv-pair.observed)/5.)
                    values.append(difference.ravel()/np.sqrt(len(points)))
                for key, (points, measured, _) in matches.items():
                    uv, _ = cameras[key].project(transform(points, current))
                    values.append(match_weight*(uv-measured).ravel()/(5*np.sqrt(len(points))))
                if scale_count:
                    values.append(delta[6:]*.7)
                return np.concatenate(values)

            start = np.r_[np.zeros(6), scales]
            bounds = np.r_[[.24]*3, [.016 if scale_count else .018]*3, [.34]*scale_count]
            step = least_squares(residual, start, bounds=(-bounds, bounds), max_nfev=12,
                                 loss='soft_l1', f_scale=.10, x_scale='jac').x
            correction = se3(step[:6])
            pose = pose.copy()
            pose[:3, :3] = correction[:3, :3] @ pose[:3, :3]
            pose[:3, 3] += step[3:6]
            if scale_count:
                scales = step[6:]
                model = scaled(vertices, scales)
            cost = score(model, pose)
            if cost < best_score:
                best_score, best_pose, best_model = cost, pose, model
                best_scale = np.broadcast_to(np.exp(scales), (3,)) if scale_count else np.ones(3)
    quality = {'surface_score_before': initial_score, 'surface_score_after': best_score,
               'axis_scale': best_scale.tolist()}
    if pose_cost is not None:
        quality.update(fit_cost=best_score, surface_score_before=initial_score-pose_cost(seeds[0]),
                       surface_score_after=best_score-pose_cost(best_pose))
    return best_model, best_pose, quality
