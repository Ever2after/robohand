"""Publish a separate RGB-D refined analysis from a completed fitting run."""
import argparse
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np

from .geometry import transform, triangulate
from .hand_vision import HandLandmarker, MHRFitter
from .objects import Mesh, RGBFeatureTracker
from .pipeline import Pipeline, configure_runtime, read_json, write_json
from .surface_fit import SurfaceFit, refine_object


class HandEvidence:
    """Recover a failed camera observation using a crop from multiview geometry."""
    def __init__(self, checkpoint, config):
        self.checkpoint = checkpoint
        self.config = config
        self.segmenter = None
        self.detector = None

    @staticmethod
    def landmark_agreement(data, projected):
        valid = (data[:, 2] > .1) & np.isfinite(data).all(axis=1)
        if valid.sum() < 7:
            return np.inf
        return np.median(np.linalg.norm(data[valid, :2]-projected[valid], axis=1))

    def recover(self, view, projected):
        from .segmentation import Sam3Segmenter

        if self.segmenter is None:
            self.segmenter = Sam3Segmenter(self.checkpoint, self.config['device'], .28)
            self.detector = HandLandmarker(self.config['hands']['checkpoint'])
        rgb = view['rgb']
        height, width = rgb.shape[:2]
        low = np.maximum(np.floor(projected.min(axis=0)-42).astype(int), 0)
        high = np.minimum(np.ceil(projected.max(axis=0)+42).astype(int), [width, height])
        if np.min(high-low) < 32:
            return None, None
        x0, y0 = low
        x1, y1 = high
        crop = rgb[y0:y1, x0:x1]
        region = self.segmenter.predict(crop, [{'id': 'hand', 'prompt': 'hand', 'multiple': True}])['hand']['mask']
        _, labels, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8))
        candidates = []
        local_joints = np.rint(projected-low).astype(int)
        inside = np.all((local_joints >= 0) & (local_joints < high-low), axis=1)
        xx, yy = local_joints[inside].T
        for label in range(1, len(stats)):
            if stats[label, cv2.CC_STAT_AREA] < 100:
                continue
            component = (labels == label).astype(np.uint8)
            neighborhood = cv2.dilate(component, np.ones((25, 25), np.uint8))
            support = int(neighborhood[yy, xx].sum())
            if support >= 7:
                candidates.append((support, component))
        if not candidates:
            return None, None
        region = max(candidates, key=lambda entry: entry[0])[1]
        mask = np.zeros((height, width), bool)
        mask[y0:y1, x0:x1] = region
        best, error = None, 25.
        for candidate in self.detector.predict(crop, region).values():
            points = np.asarray(candidate['keypoints'])
            points[:, :2] += low
            agreement = self.landmark_agreement(points, projected)
            if agreement < error:
                best, error = points, agreement
        return mask, best

    def update(self, output, index, target, views, masks, keypoints, joints):
        recovered = []
        for key, view in views.items():
            projected, z = view['camera'].project(joints)
            if not np.isfinite(projected).all() or np.min(z) <= .02:
                continue
            old = keypoints.get(key)
            if old is not None and self.landmark_agreement(old, projected) < 32:
                continue
            mask, points = self.recover(view, projected)
            keypoints.pop(key, None)
            annotation = output.root/'keypoints'/key/f'{index:06d}.json'
            saved = read_json(annotation)
            if points is None:
                saved.pop(target['side'], None)
            else:
                keypoints[key] = points
                saved[target['side']] = {'keypoints': points.tolist(), 'score': float(points[:, 2].max())}
            write_json(annotation, saved)
            if mask is not None:
                masks[key] = mask
                path = output.observation_path(key, index)
                with np.load(path, allow_pickle=False) as archive:
                    arrays = dict(archive)
                arrays[f'mask_{target["id"]}'] = mask.astype(np.uint8)
                np.savez_compressed(path, **arrays)
                recovered.append(key)
        return recovered

    def close(self):
        if self.detector is not None:
            self.detector.close()


def prepare_output(source, name):
    folder = source.root.parent/name
    folder.mkdir(exist_ok=True)
    config = {**source.config, 'run': name}
    config_path = folder/'config.json'
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f'{folder} already contains another config')
    if (folder/'run.json').exists():
        state = read_json(folder/'run.json')
        if state.get('parent_run') != source.state['id']:
            raise ValueError(f'{folder} already contains an unrelated analysis')
    else:
        state = {**source.state, 'id': name, 'parent_run': source.state['id']}
    write_json(config_path, config)
    for directory in ('observations', 'keypoints'):
        origin = source.root/directory
        if origin.exists():
            shutil.copytree(origin, folder/directory, dirs_exist_ok=True)
    state.update(available_frames=[], stages={**source.state['stages'], 'fit': {'status': 'running'}})
    state['stages'].pop('compare', None)
    write_json(folder/'run.json', state)
    return Pipeline(config_path)


def refine(source, output, evidence=None):
    (output.root/'assets').mkdir(exist_ok=True)
    (output.root/'frames').mkdir(exist_ok=True)
    reference = source.session.read(source.reference)
    frames = source.state['available_frames']
    old_rows = {row['frame_index']: row for row in map(json.loads, (source.root/'poses.jsonl').read_text().splitlines())}
    targets = {target['id']: target for target in source.targets}
    meshes, trackers, fitters, reference_corrections, initial_metrics = {}, {}, {}, {}, {}
    hand_config = source.config.get('hands', {})
    for name, target in targets.items():
        if target['kind'] == 'hand':
            fitters[name] = MHRFitter(hand_config['asset'], target['side'], hand_config.get('fit_device', 'cpu'))
            continue
        asset = source.state['assets'][name]
        mesh = Mesh.load(source.root/asset['mesh'])
        masks = source.masks_at(source.reference, name)
        base_pose = np.asarray(asset['reference_pose'])
        covariance, axes = np.linalg.eigh(np.cov(mesh.vertices.T))
        flat = covariance[0] < .12*covariance[1]
        yaw = base_pose[:3, :3] @ axes[:, 0] if flat else None
        vertices, pose, quality = refine_object(SurfaceFit(reference, masks), mesh, [base_pose], {},
                                                source.session.cameras, fit_shape=asset['source'] == 'SAM_3D_Objects', yaw_axis=yaw)
        meshes[name] = Mesh(vertices, mesh.faces, mesh.colors, mesh.source)
        meshes[name].save(output.root/asset['mesh'])
        trackers[name] = RGBFeatureTracker(reference, masks, pose)
        reference_corrections[name] = np.linalg.inv(base_pose) @ pose
        initial_metrics[name] = quality
        output.state['assets'][name] = {**asset, 'reference_pose': pose.tolist(), 'reference_refinement': quality}

    rows = []
    previous_object = {}
    for index in frames:
        views = source.session.read(index)
        old_path = source.root/'frames'/f'{index:06d}.json'
        frame = read_json(old_path)
        with np.load(old_path.with_suffix('.npz'), allow_pickle=False) as archive:
            arrays = dict(archive)
        row = old_rows[index]
        for item in frame['meshes']:
            name = item['id']
            masks = source.masks_at(index, name)
            old_metrics = frame['metrics'][name]
            observations = {}
            if item['kind'] == 'object':
                mesh = meshes[name]
                obj = row['objects'][name]
                old_pose = np.asarray(obj['T_world_from_object'])
                seed = old_pose @ reference_corrections[name]
                matches = {}
                if index == source.reference:
                    vertices, pose, improvement = mesh.vertices, seed, initial_metrics[name]
                else:
                    matches, proposal = trackers[name].match(views, masks)
                    seeds = [seed]
                    if name in previous_object:
                        previous_seed, previous_pose = previous_object[name]
                        seeds.append(seed @ np.linalg.inv(previous_seed) @ previous_pose)
                    if proposal is not None:
                        seeds.append(proposal)
                    vertices, pose, improvement = refine_object(SurfaceFit(views, masks), mesh, seeds, matches,
                                                                 source.session.cameras)
                previous_object[name] = seed, pose
                vertices = transform(vertices, pose)
                arrays[f'{name}_vertices'] = vertices.astype(np.float32)
                observations = {key: (transform(points, pose), pixels, weights) for key, (points, pixels, weights) in matches.items()}
                quality = {'status': 'rgbd_refined', 'baseline_status': old_metrics.get('status'),
                           'source': mesh.source, **improvement}
                obj.update(T_world_from_object=pose.tolist(), quality=quality)
            else:
                hand = row['hands'][name]
                keypoints = source.hand_keypoints(index, targets[name]['side'])
                recovered = evidence.update(output, index, targets[name], views, masks, keypoints,
                                            arrays[f'{name}_joints']) if evidence is not None else []
                vertices, joints, parameters, improvement = fitters[name].fit_surface(
                    SurfaceFit(views, masks), views, keypoints, hand['parameters'])
                arrays[f'{name}_vertices'] = vertices.astype(np.float32)
                arrays[f'{name}_joints'] = joints.astype(np.float32)
                observations = {key: (joints, data[:, :2], data[:, 2]) for key, data in keypoints.items()}
                quality = {**hand['quality'], 'source': 'MHR_multiview_RGBD_fit',
                           'recovered_mask_views': recovered, **improvement}
                quality.pop('registration_median_mm', None)
                if len(keypoints) >= 2:
                    xyz, confidence = triangulate(source.session.cameras, keypoints)
                    valid = (confidence > .1) & np.isfinite(xyz).all(axis=1)
                    if valid.any():
                        quality['registration_median_mm'] = float(np.median(np.linalg.norm(joints[valid]-xyz[valid], axis=1))*1000)
                hand.update(parameters=parameters, quality=quality)
                item['source'] = quality['source']
            per_camera = output.render_comparisons(index, name, views, masks, arrays[f'{name}_vertices'],
                                                  arrays[f'{name}_faces'], arrays[f'{name}_colors'], observations)
            if item['kind'] == 'object':
                observed = [value for value in per_camera.values() if value['reprojection_count']]
                if observed:
                    count = sum(value['reprojection_count'] for value in observed)
                    error = sum(value['reprojection_count']*value['reprojection_rmse_px']**2 for value in observed)
                    quality.update(rgb_views=len(observed), reprojection_rmse_px=float(np.sqrt(error/count)))
            frame['metrics'][name] = {**quality, 'cameras': per_camera}
        path = output.root/'frames'/f'{index:06d}'
        write_json(path.with_suffix('.json'), frame)
        np.savez_compressed(path.with_suffix('.npz'), **arrays)
        rows.append(row)
        output.state['available_frames'].append(index)
        output.save_state()
        print(f'Refined {source.folder.name} frame {index}', flush=True)
    (output.root/'poses.jsonl').write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows), encoding='utf-8')


def run_refinement(source, name, *, checkpoint=None, rerun=False, publish=True):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name == source.state['id']:
        raise ValueError('Refinement needs a different safe run name')
    if source.state['stages'].get('fit', {}).get('status') != 'complete':
        raise ValueError('The source fit must be complete')
    path = source.root.with_name(name)/'run.json'
    prior = read_json(path) if path.is_file() else {}
    if prior and prior.get('parent_run') != source.state['id']:
        raise ValueError(f'{path.parent} already contains an unrelated analysis')
    if prior and read_json(path.with_name('config.json')) != {**source.config, 'run': name}:
        raise ValueError(f'{path.parent} already contains another config')
    requested = str(checkpoint) if checkpoint else None
    if not rerun and prior.get('stages', {}).get('fit', {}).get('status') == 'complete':
        if prior.get('hand_image_checkpoint') != requested:
            raise ValueError('The saved refinement uses a different recovery checkpoint')
        print(f'Reusing {source.folder.name}: {name}', flush=True)
    else:
        if checkpoint and not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
        output = prepare_output(source, name)
        evidence = HandEvidence(checkpoint, source.config) if checkpoint else None
        try:
            output.state['hand_image_checkpoint'] = requested
            output.stage('fit', lambda: refine(source, output, evidence))
        finally:
            if evidence is not None:
                evidence.close()
            output.close()
    if publish:
        write_json(source.folder/'analysis/latest.json', {'run': name})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--run', default='sam31_sam3d_mhr_rgbd_v3')
    parser.add_argument('--no-publish', action='store_true')
    parser.add_argument('--rerun', action='store_true')
    parser.add_argument('--hand-image-checkpoint', type=Path, help='SAM 3 image checkpoint for recovering unreliable hand observations')
    args = parser.parse_args()
    configure_runtime()
    source = Pipeline(args.config)
    try:
        run_refinement(source, args.run, checkpoint=args.hand_image_checkpoint, rerun=args.rerun, publish=not args.no_publish)
    finally:
        source.close()


if __name__ == '__main__':
    main()
