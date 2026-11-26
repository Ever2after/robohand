"""Compare frozen generated meshes using shared calibration and a held-out silhouette."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from ..motion.geometry import Camera, transform
from ..motion.objects import Mesh, initialize_generated_mesh, masked_cloud
from ..motion.surface_fit import SurfaceFit, edge, raster_correspondences, refine_object
from ..replay.reconstruction import camera_rays


def load_views(path, observation_root):
    with np.load(path, allow_pickle=False) as archive:
        numbers, depths, images, intrinsics, extrinsics = (archive[key] for key in
            ('numbers', 'depth', 'rgb', 'intrinsics', 'extrinsics'))
    height, width = depths.shape[1:]
    masks = {str(number): cv2.resize(cv2.imread(str(observation_root/f'IMG_{number}.png'), 0),
                                     (width, height), interpolation=cv2.INTER_NEAREST) > 0 for number in numbers}
    anchor_mask = masks[str(numbers[0])]
    positive = (depths[0] > 0) & np.isfinite(depths[0]) & anchor_mask
    # Normalizing the estimated camera scale keeps solver thresholds comparable.
    # The scale is arbitrary because the capture lacks a physical reference.
    unit = .65/np.median(depths[0][positive])
    views = {}
    for number, depth, image, k, extrinsic in zip(numbers, depths, images, intrinsics, extrinsics):
        key = str(number)
        intr = dict(width=width, height=height, fx=float(k[0, 0]), fy=float(k[1, 1]),
                    ppx=float(k[0, 2]), ppy=float(k[1, 2]), model='distortion.none')
        pose = np.eye(4)
        pose[:3] = extrinsic[:3]
        pose[:3, 3] *= unit
        camera = Camera(key, intr, np.linalg.inv(pose), camera_rays(intr))
        views[key] = {'rgb': image, 'depth': np.nan_to_num(depth*unit), 'camera': camera}
    return views, masks


def mask_score(camera, vertices, faces, mask):
    uv, z = camera.project(vertices)
    _, triangles, _ = raster_correspondences(uv, z, faces, *mask.shape)
    silhouette = triangles >= 0
    union = (mask | silhouette).sum()
    iou = float((mask & silhouette).sum()/union) if union else 0.
    reference_edge, mesh_edge = edge(mask), edge(silhouette)
    errors = None
    if reference_edge.any() and mesh_edge.any():
        nearest = lambda boundary: cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        errors = np.r_[nearest(reference_edge)[mesh_edge], nearest(mesh_edge)[reference_edge]]
    return {'iou': iou, 'contour_mean_px': float(errors.mean()) if errors is not None else None,
            'contour_p95_px': float(np.percentile(errors, 95)) if errors is not None else None}, silhouette


def register_mesh(mesh, training, masks):
    cloud = masked_cloud(training, masks)
    canonical, initial, _ = initialize_generated_mesh(mesh, cloud)
    _, source_basis = np.linalg.eigh(np.cov(canonical.vertices.T))
    _, target_basis = np.linalg.eigh(np.cov(cloud.T))
    trials = [initial]
    for signs in itertools.product((-1, 1), repeat=3):
        rotation = target_basis @ np.diag(signs) @ source_basis.T
        if np.linalg.det(rotation) < .99:
            continue
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = np.median(cloud, axis=0)-rotation @ np.median(canonical.vertices, axis=0)
        trials.append(pose)
    low_poly = canonical.simplified(16000)
    # Estimated depth is an initialization and a weak cue. Geometry stays fixed
    # up to a rigid motion and a single scale shared across all training views.
    fit = SurfaceFit(training, masks, stride=1, depth_weight=3.)
    _, pose, result = refine_object(fit, low_poly, trials, {}, {}, fit_scale=True,
                                     yaw_axis=target_basis[:, 0])
    return transform(canonical.vertices*result['axis_scale'][0], pose)


def overlay(image, measured, predicted, note):
    result = image.copy()
    actual_edge, predicted_edge = edge(measured), edge(predicted)
    for pixels, color in ((measured & ~predicted, [43, 226, 241]), (predicted & ~measured, [247, 103, 175])):
        result[pixels] = .72*result[pixels]+.28*np.asarray(color)
    result[actual_edge] = [43, 226, 241]
    result[predicted_edge] = [247, 103, 175]
    result[actual_edge & predicted_edge] = [255, 255, 255]
    result = cv2.copyMakeBorder(result, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 28, 37))
    cv2.putText(result, note, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .48, (232, 241, 251), 1, cv2.LINE_AA)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    spec = json.loads(args.spec.read_text())
    root = Path(spec['output_directory'])
    detail = []
    contact = []
    for group in spec['capture_groups']:
        if group['validation'] is None:
            continue
        directory = root/group['id']
        views, masks = load_views(directory/'evaluation_depth.npz', root/'masks')
        key = str(group['validation'])
        reference_view = views[key]
        training = {str(i): views[str(i)] for i in group['generation']}
        details = {'group': group['id'], 'label': group['label'], 'single_input': group['anchor'],
                   'multi_inputs': group['generation'], 'held_out': group['validation']}
        panels = []
        for mode in ('single', 'multi'):
            mesh = Mesh.load(directory/f'{mode}.glb')
            vertices = register_mesh(mesh, training, masks)
            metrics, predicted = mask_score(reference_view['camera'], vertices, mesh.faces, masks[key])
            per_view = [mask_score(view['camera'], vertices, mesh.faces, masks[k])[0]['iou']
                        for k, view in training.items()]
            details[mode] = {**metrics, 'registration_iou': per_view, 'vertices': len(mesh.vertices), 'faces': len(mesh.faces)}
            caption = f'{mode.upper()}  |  IMG_{key}  |  IoU {metrics["iou"]:.1%}'
            panel = overlay(reference_view['rgb'], masks[key], predicted, caption)
            panels.append(panel)
        row = np.hstack(panels)
        cv2.imwrite(str(directory/'heldout_comparison.png'), cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
        contact.append(cv2.resize(row, None, fx=.65, fy=.65))
        detail.append(details)
        print(group['id'], json.dumps(details, ensure_ascii=False), flush=True)
    comparison = np.vstack([np.hstack(contact[i:i+2]) for i in range(0, len(contact), 2)]) if len(contact) % 2 == 0 else np.vstack(contact)
    cv2.imwrite(str(root/'heldout_comparison.png'), cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
    (root/'metrics.json').write_text(json.dumps(detail, ensure_ascii=False, indent=2)+'\n')
    with (root/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['object', 'validation_photo', 'single_iou', 'multi_iou', 'single_boundary_p95_px', 'multi_boundary_p95_px'])
        for row in detail:
            writer.writerow([row['label'], f'IMG_{row["held_out"]}', row['single']['iou'], row['multi']['iou'],
                             row['single']['contour_p95_px'], row['multi']['contour_p95_px']])


if __name__ == '__main__':
    main()
