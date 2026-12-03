"""Align Omega camera poses to the metric board and verify RGB reprojection."""

import cv2
import numpy as np

from ...calibration.geometry import board_model, world_corners
from .recording import CAMERAS, DEPTH_CAMERAS, RGB_CAMERAS, RGB_SIZE, frame_folders, read_json, write_json


def mean_rotation(rotations):
    u, _, vt = np.linalg.svd(np.mean(rotations, axis=0))
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def rotation_degrees(first, second):
    traces = np.trace(first @ np.swapaxes(second, -1, -2), axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((traces - 1) / 2, -1, 1)))


def camera_pose(rotation, center):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, center
    return pose


def register(extrinsics, anchors):
    """Fit one similarity transform from the model world to three calibrated D405s."""
    rotation = np.swapaxes(extrinsics[:, :, :3], 1, 2)
    center = -(rotation @ extrinsics[:, :, 3:]).squeeze(2)
    n = len(anchors)
    anchor_rotations, anchor_centers = anchors[:, :3, :3], anchors[:, :3, 3]
    alignment = mean_rotation(anchor_rotations @ np.swapaxes(rotation[:n], 1, 2))
    centers = center @ alignment.T
    x = centers[:n] - centers[:n].mean(axis=0)
    y = anchor_centers - anchor_centers.mean(axis=0)
    scale = float(np.sum(x * y) / np.sum(x * x)) if np.any(x) else 0.
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('VGGT-Omega anchors do not define a positive metric scale')
    shift = np.mean(anchor_centers - scale * centers[:n], axis=0)
    positions, rotations = scale * centers + shift, alignment @ rotation
    distances = np.linalg.norm(positions[:n] - anchor_centers, axis=1)
    angles = rotation_degrees(rotations[:n], anchor_rotations)
    poses = np.array([camera_pose(r, c) for r, c in zip(rotations, positions)])
    return poses, {'scale': scale, 'anchor_center_rmse_mm': float(np.sqrt(np.mean(distances**2)) * 1000),
                   'anchor_rotation_mean_deg': float(np.mean(angles))}


def project(points, pose, intrinsics):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    depth = camera[:, 2]
    return (camera @ intrinsics.T)[:, :2] / np.where(depth[:, None] > 0, depth[:, None], 1), depth


def board_observations(paths, board):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.CharucoDetector(board_model(board), cv2.aruco.CharucoParameters(), params)
    observations = {}
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Could not read calibration image {path}')
        sizes = np.array(RGB_SIZE) / image.shape[1::-1]
        corners, ids, _, _ = detector.detectBoard(image)
        if ids is not None:
            for index, pixel in zip(ids.ravel(), corners.reshape(-1, 2)):
                observations.setdefault(int(index), []).append((pixel.astype(float) + .5) * sizes - .5)
    indices = np.array(sorted(observations), dtype=int)
    pixels = np.array([np.median(observations[index], axis=0) for index in indices]).reshape(-1, 2)
    return world_corners(board)[indices], pixels, {int(i): len(observations[i]) for i in indices}


def pnp(points, pixels, intrinsics, seed):
    extrinsics = np.linalg.inv(seed)
    rvec = cv2.Rodrigues(extrinsics[:3, :3])[0]
    tvec = np.ascontiguousarray(extrinsics[:3, 3])
    ok, rvec, tvec = cv2.solvePnP(points, pixels, intrinsics, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    extrinsics = camera_pose(cv2.Rodrigues(rvec)[0], tvec.ravel())
    pose = np.linalg.inv(extrinsics)
    depth = points @ extrinsics[2, :3] + extrinsics[2, 3]
    return pose if np.min(depth) > 0 and pose[2, 3] > 0 else None


def residuals(points, pixels, pose, intrinsics):
    projected, _ = project(points, pose, intrinsics)
    return np.linalg.norm(projected - pixels, axis=1)


def fit_board(points, pixels, intrinsics, seed):
    """Refine pose and a common focal multiplier, regularized toward the Omega estimate."""
    low, high = np.log([.6, 1.7])
    for _ in range(3):
        grid = np.linspace(low, high, 25)
        candidates = []
        for scale in grid:
            k = intrinsics.copy()
            k[0, 0] *= np.exp(scale)
            k[1, 1] *= np.exp(scale)
            pose = pnp(points, pixels, k, seed)
            if pose is None:
                candidates.append((float('inf'), pose, k))
                continue
            errors = residuals(points, pixels, pose, k)
            candidates.append((np.mean(np.hypot(1, errors) - 1) + 1.5 * scale**2, pose, k))
        index = min(range(len(grid)), key=lambda i: candidates[i][0])
        _, pose, k = candidates[index]
        low, high = grid[max(0, index - 1)], grid[min(len(grid) - 1, index + 1)]
    return pose, k


def metrics(errors):
    return {'count': len(errors), 'rmse_px': float(np.sqrt(np.mean(errors**2))),
            'median_px': float(np.median(errors)), 'p95_px': float(np.percentile(errors, 95))}


def intrinsics_and_pose(pose, intrinsics):
    return {'T_board_from_camera': pose.tolist(), 'K': intrinsics.tolist()}


def refine(estimate, intrinsics, points, pixels, counts):
    original = intrinsics_and_pose(estimate, intrinsics)
    result = {'vggt': original, 'projection': original, 'method': 'VGGT-Omega', 'board_observation_counts': counts}
    if len(points) < 9 or cv2.contourArea(cv2.convexHull(pixels.astype(np.float32))) < 400:
        return result
    # Hold out entire corner IDs so repeated captures do not leak validation points.
    folds = np.arange(len(points)) % 3
    held_out = np.empty(len(points))
    for fold in range(3):
        train = folds != fold
        pose, k = fit_board(points[train], pixels[train], intrinsics, estimate)
        if pose is None:
            return result
        held_out[~train] = residuals(points[~train], pixels[~train], pose, k)
    baseline = residuals(points, pixels, estimate, intrinsics)
    result['board_validation'] = {'vggt': metrics(baseline), 'refined_held_out': metrics(held_out)}
    if np.median(held_out) < np.median(baseline):
        pose, k = fit_board(points, pixels, intrinsics, estimate)
        if pose is not None:
            result.update(projection=intrinsics_and_pose(pose, k), method='VGGT-Omega + ChArUco',
                          center_change_mm=float(np.linalg.norm(pose[:3, 3] - estimate[:3, 3]) * 1000),
                          rotation_change_deg=float(rotation_degrees(pose[:3, :3], estimate[:3, :3])))
    return result


def depth_anchors(calibration):
    return np.array([calibration['cameras'][camera]['T_board_from_camera'] for camera in DEPTH_CAMERAS])


def align(frames, predictions, charuco, output):
    cv2.setNumThreads(1)
    if charuco is not None and not charuco.is_dir():
        raise ValueError(f'ChArUco capture directory was not found: {charuco}')
    calibrations = [read_json(folder / 'calibration.json') for folder in frame_folders(frames)]
    calibration = calibrations[0]
    anchors = depth_anchors(calibration)
    if any(item['board'] != calibration['board'] or not np.allclose(depth_anchors(item), anchors)
           for item in calibrations[1:]):
        raise ValueError('Selected takes must use a common board frame and fixed D405 positions')
    model = read_json(predictions / 'model.json')
    files = model.pop('predictions', None)
    paths = [predictions / file for file in files] if files is not None else sorted(predictions.glob('*.npz'))
    if not paths:
        raise ValueError('No VGGT-Omega predictions to register')
    poses, intrinsics, diagnostics = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            e, k = data['extrinsics'], data['intrinsics']
            if e.shape != (len(CAMERAS), 3, 4) or k.shape != (len(CAMERAS), 3, 3):
                raise ValueError(f'{path}: expected poses for the seven cameras')
            transforms, fit = register(e, anchors)
            poses.append(transforms)
            intrinsics.append(k)
            diagnostics.append({'snapshot': path.stem, 'time_s': float(data['time']), **fit})
    quality = [fit['anchor_center_rmse_mm'] + 4 * fit['anchor_rotation_mean_deg'] for fit in diagnostics]
    best = np.argsort(quality)[:int(np.ceil(len(quality) * .67))]
    poses, intrinsics = np.array(poses)[best], np.median(np.array(intrinsics)[best], axis=0)
    cameras = {}
    for i, camera in enumerate(RGB_CAMERAS, start=len(DEPTH_CAMERAS)):
        p = poses[:, i]
        center = np.median(p[:, :3, 3], axis=0)
        estimate = camera_pose(mean_rotation(p[:, :3, :3]), center)
        paths = sorted(charuco.glob(f'frame_*/{camera}_color.jpg')) if charuco else []
        observations = board_observations(paths, calibration['board'])
        cameras[camera] = refine(estimate, intrinsics[i], *observations)
        print(f'{camera}: {cameras[camera]["method"]}', flush=True)
    write_json(output, {'coordinates': 'ChArUco board, meters, +Z up', 'model': model,
                        'snapshots': diagnostics, 'consensus_snapshots': [diagnostics[i]['snapshot'] for i in best],
                        'depth': dict(zip(DEPTH_CAMERAS, anchors.tolist())), 'rgb': cameras,
                        'rgb_image_size': RGB_SIZE, 'board_size_m': calibration['board']['size_m']})
