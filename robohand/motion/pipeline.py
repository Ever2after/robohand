"""Offline stages with restartable artifacts and explicit model provenance."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np

from ..paths import DATA_ROOT, REPO_ROOT
from ..replay.overlays import calibration_signature
from .objects import Mesh, RGBFeatureTracker, fit_depth_pose, initialize_generated_mesh, masked_cloud
from .geometry import transform
from .render import compare, reprojection_pairs
from .session import RGBDSession


STAGES = ('segment', 'mesh', 'hand_observations', 'fit', 'compare')
DEPENDENTS = {
    'segment': ('mesh', 'hand_observations', 'fit', 'compare'),
    'mesh': ('fit', 'compare'),
    'hand_observations': ('fit', 'compare'),
    'fit': ('compare',),
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_image(path, rgb, parameters=()):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), list(parameters)):
        raise OSError(f'Cannot write {path}')


class Pipeline:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.config = read_json(self.config_path)
        validate_config(self.config)
        self.folder = Path(self.config['session']).resolve()
        name = self.config.get('run', 'hand_object_v1')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError('Run names must contain only letters, numbers, _ or -')
        self.root = self.folder/'analysis'/name
        self.root.mkdir(parents=True, exist_ok=True)
        self.targets = self.config['targets']
        ids = [target['id'] for target in self.targets]
        if len(set(ids)) != len(ids) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', key) for key in ids):
            raise ValueError('Target IDs must be unique safe names')
        for target in self.targets:
            if target.get('kind') not in {'hand', 'object'} or not target.get('prompt'):
                raise ValueError('Each target needs kind=hand/object and a SAM prompt')
        self.state_path = self.root/'run.json'
        self.state = read_json(self.state_path) if self.state_path.exists() else {
            'format_version': 1, 'id': name, 'session': self.folder.name,
            'coordinates': 'board', 'units': 'meters', 'stages': {}, 'targets': self.targets}
        old_config = self.root/'config.json'
        if old_config.exists() and read_json(old_config) != self.config:
            raise ValueError('This run already uses a different config; choose a new run name to avoid stale artifacts')
        write_json(old_config, self.config)
        self.session = RGBDSession(self.folder)
        sampling = self.config.get('frames', {})
        start = int(sampling.get('start', 0))
        stop = min(int(sampling.get('stop', self.session.sequence.count)), self.session.sequence.count)
        step = int(sampling.get('step', 1))
        if step < 1 or start < 0 or stop <= start:
            raise ValueError('Invalid frame interval')
        self.indices = list(range(start, stop, step))
        self.reference = int(self.config.get('reference_frame', start))
        if self.reference not in self.indices:
            raise ValueError('reference_frame must be one of the sampled frames')
        signature = calibration_signature(self.session.sequence.calibration)
        if self.state.get('available_frames') and self.state.get('calibration_signature') != signature:
            self.session.close()
            raise ValueError('Saved poses use a different calibration; choose a new run name')
        self.state.update(frame_indices=self.indices, fps=self.session.sequence.fps,
                          calibration_file=str(self.session.sequence.calibration_path),
                          calibration_signature=signature)
        self.save_state()

    def close(self):
        self.session.close()

    def save_state(self):
        self.state['updated_at'] = datetime.now(timezone.utc).isoformat()
        write_json(self.state_path, self.state)

    def stage(self, name, function):
        for dependent in DEPENDENTS.get(name, ()):
            self.state['stages'].pop(dependent, None)
        self.state['stages'][name] = {'status': 'running'}
        self.save_state()
        try:
            function()
        except (FileNotFoundError, ImportError, ModuleNotFoundError) as error:
            self.state['stages'][name] = {'status': 'blocked', 'reason': str(error)}
            self.save_state()
            raise
        except Exception as error:
            self.state['stages'][name] = {'status': 'failed', 'reason': str(error)}
            self.save_state()
            raise
        self.state['stages'][name] = {'status': 'complete'}
        self.save_state()
        if name == 'segment':
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f'Completed stage: {name}', flush=True)

    def observation_path(self, key, index):
        return self.root/'observations'/key/f'{index:06d}.npz'

    def masks_at(self, index, target_id):
        masks = {}
        for key in self.session.cameras:
            with np.load(self.observation_path(key, index), allow_pickle=False) as data:
                masks[key] = data[f'mask_{target_id}'].astype(bool)
        return masks

    def export_images(self):
        for index in self.indices:
            views = self.session.read(index)
            for key, view in views.items():
                root = self.root/'images'/key
                root.mkdir(parents=True, exist_ok=True)
                path = root/f'{index:06d}.jpg'
                if not path.exists():
                    write_image(path, view['rgb'], [cv2.IMWRITE_JPEG_QUALITY, 98])

    def segment(self):
        from .segmentation import Sam31VideoSegmenter

        cfg = self.config['segmentation']
        device = self.config.get('device', 'cuda:7')
        self.export_images()
        model = Sam31VideoSegmenter(cfg['checkpoint'], device, cfg.get('confidence', .35))
        for key, camera in self.session.cameras.items():
            shape = camera.intrinsics['height'], camera.intrinsics['width']
            results = {i: {} for i in range(len(self.indices))}
            for target in self.targets:
                for sample, mask, score in model.video(self.root/'images'/key, target, len(self.indices), key):
                    if sample not in results:
                        continue
                    results[sample][f'mask_{target["id"]}'] = np.zeros(shape, np.uint8) if mask is None else mask.astype(np.uint8)
                    results[sample][f'score_{target["id"]}'] = np.float32(score)
            for sample, index in enumerate(self.indices):
                for target in self.targets:
                    results[sample].setdefault(f'mask_{target["id"]}', np.zeros(shape, np.uint8))
                    results[sample].setdefault(f'score_{target["id"]}', np.float32(0))
                path = self.observation_path(key, index)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **results[sample])
            print(f'SAM 3.1 video segmentation: {key}', flush=True)
        self.state['segmentation'] = {'backend': 'sam3.1', 'checkpoint': str(cfg['checkpoint'])}

    def mesh(self, targets=None):
        views = self.session.read(self.reference)
        root = self.root/'assets'
        root.mkdir(exist_ok=True)
        self.state.setdefault('assets', {})
        for target in self.targets if targets is None else targets:
            if target['kind'] != 'object':
                continue
            name = target['id']
            masks = self.masks_at(self.reference, name)
            generated = self.generate_mesh(target, views, masks)
            mesh, pose, metric = initialize_generated_mesh(generated, masked_cloud(views, masks))
            original_faces = len(mesh.faces)
            mesh = mesh.simplified()
            mesh.save(root/f'{name}.npz')
            asset = {'mesh': f'assets/{name}.npz', 'source': mesh.source, 'kind': 'object',
                     'reference_frame': self.reference, 'reference_pose': pose.tolist(),
                     'faces': len(mesh.faces), 'original_faces': original_faces, **metric}
            self.state['assets'][name] = asset
            self.save_state()
            print(f'Object asset: {name}, {mesh.source}, {len(mesh.vertices)} vertices', flush=True)

    def generate_mesh(self, target, views, masks):
        config = self.config['sam3d']
        key = target.get('reference_camera', next(iter(views)))
        if key not in views:
            raise ValueError(f'Unknown SAM 3D reference camera: {key}')
        if not masks[key].any():
            raise ValueError(f'No reference mask for {target["id"]} in {key}')
        folder = self.root/'sam3d_inputs'/target['id']
        folder.mkdir(parents=True, exist_ok=True)
        mesh = folder/'mesh.npz'
        metadata = folder/'inputs.json'
        view = views[key]
        points = view['camera'].rays * view['depth'][..., None]
        points[view['depth'] == 0] = np.nan
        digest = hashlib.sha256()
        digest.update(Path(config['config']).read_bytes())
        for array in (view['rgb'], masks[key], points):
            digest.update(array.tobytes())
        inputs = {'camera': key, 'frame': self.reference, 'digest': digest.hexdigest()}
        if not (mesh.is_file() and metadata.is_file() and read_json(metadata) == inputs):
            for field in ('python', 'repo'):
                if not Path(config[field]).exists():
                    raise FileNotFoundError(f'SAM 3D {field} is unavailable: {config[field]}')
            write_image(folder/'image.png', view['rgb'])
            if not cv2.imwrite(str(folder/'mask.png'), masks[key].astype(np.uint8)*255):
                raise OSError(f'Cannot write SAM 3D mask in {folder}')
            np.save(folder/'pointmap.npy', points, allow_pickle=False)
            env = os.environ.copy()
            runtime = str(DATA_ROOT/'runtime/root/usr/lib/x86_64-linux-gnu')
            env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, (runtime, env.get('LD_LIBRARY_PATH'))))
            env.setdefault('CUDA_HOME', '/usr/local/cuda')
            env.setdefault('MAX_JOBS', '4')
            device = self.config.get('device', 'cuda:7')
            if device.startswith('cuda:'):
                env['CUDA_VISIBLE_DEVICES'] = device.split(':', 1)[1]
            subprocess.run([str(Path(config['python']).absolute()), '-m', 'robohand.motion.sam3d_worker',
                '--repo', str(Path(config['repo']).resolve()), '--config', str(Path(config['config']).resolve()),
                '--image', str(folder/'image.png'), '--mask', str(folder/'mask.png'),
                '--output', str(mesh), '--pointmap', str(folder/'pointmap.npy')],
                cwd=REPO_ROOT, env=env, check=True)
            write_json(metadata, inputs)
        return Mesh.load(mesh)

    def hand_observations(self):
        hand_targets = [target for target in self.targets if target['kind'] == 'hand']
        if not hand_targets:
            return
        cfg = self.config['hands']
        from .hand_vision import HandLandmarker
        detector = HandLandmarker(cfg['checkpoint'], cfg.get('swap_handedness', False))
        try:
            for index in self.indices:
                for key, view in self.session.read(index).items():
                    path = self.observation_path(key, index)
                    with np.load(path, allow_pickle=False) as source:
                        arrays = {name: source[name] for name in source.files}
                    union = arrays.get('sam_hand_union')
                    if union is None:
                        union = np.any([arrays[f'mask_{t["id"]}'] > 0 for t in hand_targets], axis=0)
                    arrays['sam_hand_union'] = union
                    result = detector.predict(view['rgb'], union)
                    root = self.root/'keypoints'/key
                    root.mkdir(parents=True, exist_ok=True)
                    write_json(root/f'{index:06d}.json', result)
                    for target in hand_targets:
                        side = target['side']
                        separated = np.zeros_like(union)
                        if side in result:
                            uv = np.asarray(result[side]['keypoints'])[:, :2]
                            low = np.maximum(np.floor(uv.min(0)-15).astype(int), [0, 0])
                            high = np.minimum(np.ceil(uv.max(0)+15).astype(int), [union.shape[1], union.shape[0]])
                            separated[low[1]:high[1], low[0]:high[0]] = union[low[1]:high[1], low[0]:high[0]]
                        arrays[f'mask_{target["id"]}'] = separated.astype(np.uint8)
                    np.savez_compressed(path, **arrays)
                print(f'Image hand observations: frame {index}', flush=True)
        finally:
            detector.close()

    def hand_keypoints(self, index, side):
        result = {}
        for key in self.session.cameras:
            annotations = read_json(self.root/'keypoints'/key/f'{index:06d}.json')
            if side in annotations:
                result[key] = np.asarray(annotations[side]['keypoints'], dtype=float)
        return result

    def render_comparisons(self, index, name, views, masks, vertices, faces, colors, observations):
        metrics = {}
        for key, view in views.items():
            observed = observations.get(key)
            pairs = reprojection_pairs(view['camera'], *observed) if observed is not None else None
            metrics[key], overlay, residual = compare(view, masks[key], vertices, faces, colors, reprojection=pairs)
            root = self.root/'comparisons'/key
            root.mkdir(parents=True, exist_ok=True)
            for suffix, image in (('overlay', overlay), ('residual', residual)):
                path = root/f'{index:06d}_{name}_{suffix}.jpg'
                ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
                if not ok:
                    raise OSError(f'Cannot encode {path}')
                temporary = path.with_suffix('.tmp')
                temporary.write_bytes(encoded.tobytes())
                temporary.replace(path)
        return metrics

    def compare(self):
        """Refresh per-view diagnostics from existing fits and observations."""
        frames = self.state.get('available_frames', [])
        if not frames or self.state['stages'].get('fit', {}).get('status') != 'complete':
            raise ValueError('Complete the fit stage before refreshing comparisons')
        rows = {row['frame_index']: row for row in map(json.loads, (self.root/'poses.jsonl').read_text().splitlines())}
        targets = {target['id']: target for target in self.targets}
        reference_views = self.session.read(self.reference)
        trackers = {name: RGBFeatureTracker(reference_views, self.masks_at(self.reference, name),
                                             np.asarray(info['reference_pose']))
                    for name, info in self.state['assets'].items() if info['kind'] == 'object'}
        for index in frames:
            views = self.session.read(index)
            path = self.root/'frames'/f'{index:06d}.json'
            frame = read_json(path)
            with np.load(path.with_suffix('.npz'), allow_pickle=False) as arrays:
                for item in frame['meshes']:
                    name = item['id']
                    masks = self.masks_at(index, name)
                    observations = {}
                    if item['kind'] == 'object' and index != self.reference:
                        pose = np.asarray(rows[index]['objects'][name]['T_world_from_object'])
                        matches, _ = trackers[name].match(views, masks)
                        observations = {key: (transform(points, pose), pixels, weight)
                                        for key, (points, pixels, weight) in matches.items()}
                    elif item['kind'] == 'hand':
                        joints = arrays[f'{name}_joints']
                        observations = {key: (joints, data[:, :2], data[:, 2]) for key, data in
                                        self.hand_keypoints(index, targets[name]['side']).items()}
                    frame['metrics'][name]['cameras'] = self.render_comparisons(
                        index, name, views, masks, arrays[f'{name}_vertices'], arrays[f'{name}_faces'],
                        arrays[f'{name}_colors'], observations)
            write_json(path, frame)
            print(f'Refreshed comparisons for frame {index}', flush=True)

    def fit(self):
        from .hand_vision import MHRFitter
        frames_root = self.root/'frames'
        frames_root.mkdir(exist_ok=True)
        reference_views = self.session.read(self.reference)
        trackers, meshes, poses = {}, {}, {}
        hand_fitters = {}
        cfg = self.config.get('hands', {})
        for target in self.targets:
            name = target['id']
            if target['kind'] == 'object':
                info = self.state['assets'][name]
                meshes[name] = Mesh.load(self.root/info['mesh'])
                poses[name] = np.asarray(info['reference_pose'])
                trackers[name] = RGBFeatureTracker(reference_views, self.masks_at(self.reference, name), poses[name])
            else:
                hand_fitters[name] = MHRFitter(cfg['asset'], target['side'], device=cfg.get('fit_device', 'cpu'))
        rows = []
        self.state['available_frames'] = []
        for index in self.indices:
            views = self.session.read(index)
            arrays, frame_meshes, metrics = {}, [], {}
            row = {'frame_index': index, 't_host_s': index/self.session.sequence.fps, 'objects': {}, 'hands': {}}
            for target in self.targets:
                name = target['id']
                masks = self.masks_at(index, name)
                if sum(int(mask.sum()) for mask in masks.values()) < 25:
                    metrics[name] = {'status': 'not_observed'}
                    continue
                observations = {}
                if target['kind'] == 'object':
                    mesh = meshes[name]
                    if index == self.reference:
                        quality = {'status': 'reference_initialized', 'source': mesh.source}
                    else:
                        pose, quality, matches = trackers[name].fit(views, masks, poses[name])
                        if quality['status'] != 'rgb_fitted':
                            try:
                                pose, depth_quality = fit_depth_pose(mesh, masked_cloud(views, masks), pose, poses[name])
                                quality.update(depth_quality)
                            except ValueError as error:
                                pose = None
                                quality.update(status='insufficient_pose_evidence', reason=str(error))
                            if pose is None:
                                metrics[name] = quality
                                continue
                        poses[name] = pose
                        observations = {key: (transform(points, pose), pixels, weight)
                                        for key, (points, pixels, weight) in matches.items()}
                    vertices = transform(mesh.vertices, poses[name])
                    faces, colors = mesh.faces, mesh.colors
                    row['objects'][name] = {'T_world_from_object': poses[name].tolist(), 'quality': quality}
                else:
                    side = target['side']
                    keypoints = self.hand_keypoints(index, side)
                    try:
                        result = hand_fitters[name].fit(views, keypoints, iterations=int(cfg.get('iterations', 100)))
                    except ValueError as error:
                        metrics[name] = {'status': 'insufficient_hand_observations', 'reason': str(error)}
                        continue
                    vertices, faces = result['vertices'], result['faces']
                    colors = np.full((len(vertices), 3), [85, 190, 255] if side == 'left' else [235, 135, 230], np.uint8)
                    quality = result['metrics']
                    row['hands'][name] = {'model': 'mhr', 'parameters': result['parameters'], 'quality': quality}
                    arrays[f'{name}_joints'] = result['joints']
                    observations = {key: (result['joints'], data[:, :2], data[:, 2]) for key, data in keypoints.items()}
                arrays[f'{name}_vertices'] = np.asarray(vertices, np.float32)
                arrays[f'{name}_faces'] = np.asarray(faces, np.int32)
                arrays[f'{name}_colors'] = np.asarray(colors, np.uint8)
                source = 'MHR' if target['kind'] == 'hand' else meshes[name].source
                frame_meshes.append({'id': name, 'kind': target['kind'], 'source': quality.get('source', source)})
                per_camera = self.render_comparisons(index, name, views, masks, vertices, faces, colors, observations)
                metrics[name] = {**quality, 'cameras': per_camera}
            write_json(frames_root/f'{index:06d}.json', {'index': index, 'meshes': frame_meshes, 'metrics': metrics})
            np.savez_compressed(frames_root/f'{index:06d}.npz', **arrays)
            rows.append(row)
            self.state['available_frames'].append(index)
            self.save_state()
            print(f'Fitted frame {index}: {list(metrics)}', flush=True)
        (self.root/'poses.jsonl').write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows), encoding='utf-8')


def validate_config(config):
    if config['segmentation'].get('backend', 'sam3.1') != 'sam3.1':
        raise ValueError('Recording segmentation requires SAM 3.1 video')
    targets = config['targets']
    if any(t.get('mesh_backend', 'sam3d') != 'sam3d' for t in targets if t['kind'] == 'object'):
        raise ValueError('Recording objects require a SAM 3D mesh')
    hand_targets = [t for t in targets if t['kind'] == 'hand']
    if hand_targets:
        hands = config['hands']
        if hands.get('backend', 'mediapipe') != 'mediapipe' or hands.get('model', 'mhr') != 'mhr':
            raise ValueError('Hand fitting requires MediaPipe observations and MHR')
        if any(t.get('side') not in {'left', 'right'} for t in hand_targets):
            raise ValueError('Each hand target needs anatomical side=left/right')


def doctor(config):
    validate_config(config)
    checks = [('segmentation checkpoint', config['segmentation']['checkpoint'])]
    kinds = {target['kind'] for target in config['targets']}
    if 'object' in kinds:
        checks.extend((f'SAM 3D {key}', config['sam3d'][key]) for key in ('python', 'repo', 'config'))
    if 'hand' in kinds:
        checks.extend((('MediaPipe hand checkpoint', config['hands']['checkpoint']),
                       ('MHR hand asset', config['hands']['asset'])))
    return [{'name': label, 'ready': Path(path).exists(), 'path': path} for label, path in checks]


def configure_runtime():
    import torch

    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)


def run_stages(pipeline, names, *, rerun=False, publish=True):
    if any(name not in STAGES for name in names):
        raise ValueError(f'Expected stages from {", ".join(STAGES)}')
    for name in names:
        if not rerun and pipeline.state['stages'].get(name, {}).get('status') == 'complete':
            print(f'Reusing {pipeline.folder.name}: {name}', flush=True)
        else:
            pipeline.stage(name, getattr(pipeline, name))
    if publish and 'fit' in names:
        write_json(pipeline.folder/'analysis/latest.json', {'run': pipeline.state['id']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--stages', default='segment,mesh,hand_observations,fit')
    parser.add_argument('--doctor', action='store_true')
    parser.add_argument('--rerun', action='store_true', help='Repeat selected completed stages')
    args = parser.parse_args()
    if args.doctor:
        checks = doctor(read_json(args.config))
        print(json.dumps(checks, indent=2, ensure_ascii=False))
        return 0 if all(item['ready'] for item in checks) else 2
    configure_runtime()
    pipeline = Pipeline(args.config)
    try:
        run_stages(pipeline, args.stages.split(','), rerun=args.rerun)
        print(f'Artifacts: {pipeline.root}', flush=True)
        return 0
    finally:
        pipeline.close()


if __name__ == '__main__':
    raise SystemExit(main())
