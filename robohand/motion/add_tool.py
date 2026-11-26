"""Add a small, point-prompted tool to a completed RGB-D replay analysis."""
import argparse
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import transform
from .objects import Mesh, RGBFeatureTracker, masked_cloud
from .pipeline import Pipeline, read_json, write_json
from .segmentation import Sam31VideoSegmenter
from .surface_fit import SurfaceFit, refine_object


def prompts_from_mask(mask, hsv):
    y, x = np.nonzero(mask)
    if len(x) < 40:
        return None
    xy = np.column_stack((x, y))
    center = xy.mean(0)
    _, axes = np.linalg.eigh(np.cov(xy.T))
    along = (xy-center) @ axes[:, 1]
    low, high = np.percentile(along, [8, 92])
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    preference = distance[y, x]+2*(1-hsv[y, x, 1]/255.)
    positives = [xy[(preference-.55*np.abs(along-position)).argmax()] for position in np.linspace(low, high, 5)]
    negatives = []
    for side in (-1, 1):
        for offset in (-.23, .20):
            px, py = np.rint(center+offset*(high-low)*axes[:, 1]+12*side*axes[:, 0]).astype(int)
            if 0 <= px < mask.shape[1] and 0 <= py < mask.shape[0] and not mask[py, px]:
                negatives.append([px, py])
    return (np.asarray(positives+negatives)/mask.shape[::-1]).tolist(), [1]*len(positives)+[0]*len(negatives)


def segment_tool(pipeline, spec):
    import torch

    target = spec['target']
    model = Sam31VideoSegmenter(pipeline.config['segmentation']['checkpoint'], pipeline.config['device'], .25)
    hand_names = [item['id'] for item in pipeline.targets if item['kind'] == 'hand']
    indices = pipeline.indices
    for key, info in spec['views'].items():
        x0, y0, x1, y1 = info['crop']
        width, height = x1-x0, y1-y0
        crop_root = pipeline.root/'tool_images'/key
        crop_root.mkdir(parents=True, exist_ok=True)
        samples = {}
        images = []
        stream = pipeline.session.sequence.sequences[key]
        for index in range(indices[0], indices[-1]+1):
            with stream.lock:
                rgb = stream._read('color', stream.color_path, index)
            bgr = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
            images.append(cv2.resize(bgr, (2*width, 2*height)))
            if index in indices:
                samples[index] = bgr
                cv2.imwrite(str(crop_root/f'{index:06d}.jpg'), images[-1], [cv2.IMWRITE_JPEG_QUALITY, 98])

        first = (np.asarray(info['positive']+info['negative'])-[x0, y0])/[width, height]
        prompts = {0: (first.tolist(), [1]*len(info['positive'])+[0]*len(info['negative']))}
        seed = next((mask for frame, mask in model.track_points(crop_root, prompts, 1) if frame == 0), None)
        if seed is None or not seed.any():
            raise RuntimeError(f'No seed mask for {target["id"]} in {key}')

        text = {indices[i]: cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
                for i, mask, _ in model.video(crop_root, target, len(indices), key) if mask is not None and i < len(indices)}
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        prior = seed.astype(np.float32)
        yy, xx = np.mgrid[:prior.shape[0], :prior.shape[1]].astype(np.float32)
        previous = None
        for index, image in enumerate(images, indices[0]):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                motion = flow.calc(gray, previous, None)
                prior = cv2.remap(prior, xx+motion[..., 0], yy+motion[..., 1], cv2.INTER_LINEAR)
                prior = np.clip(3*(prior-.5)+.5, 0, 1)
            previous = gray
            if index == indices[0] or index not in samples:
                continue
            prediction = cv2.resize((prior > .5).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
            detection = text.get(index)
            if detection is not None:
                if (prediction & detection).sum() > .26*max(1, (prediction | detection).sum()):
                    prior = cv2.resize(detection.astype(np.float32), prior.shape[::-1], interpolation=cv2.INTER_NEAREST)
                prediction = detection
            prompt = prompts_from_mask(prediction, cv2.cvtColor(samples[index], cv2.COLOR_BGR2HSV))
            if prompt:
                prompts[indices.index(index)] = prompt

        reconstructed = dict(model.track_points(crop_root, prompts, len(indices)))
        camera = pipeline.session.cameras[key]
        initial_pixels = cv2.resize(seed.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).sum()
        for sample, index in enumerate(indices):
            part = reconstructed.get(sample)
            full = np.zeros((camera.intrinsics['height'], camera.intrinsics['width']), np.uint8)
            path = pipeline.observation_path(key, index)
            with np.load(path, allow_pickle=False) as archive:
                arrays = dict(archive)
            if part is not None:
                part = cv2.resize(part.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
                full[y0:y1, x0:x1] = part
                if full.sum() > 1.6*initial_pixels:
                    for hand in hand_names:
                        interior = cv2.erode(arrays[f'mask_{hand}'].astype(np.uint8), np.ones((7, 7), np.uint8))
                        full[interior > 0] = 0
                if full.sum() > 2.2*initial_pixels or full.sum() < 80:
                    full.fill(0)
            arrays[f'mask_{target["id"]}'] = full
            np.savez_compressed(path, **arrays)
            print(f'{key} frame {index}: {int(full.sum())} tool pixels', flush=True)
    del model
    torch.cuda.empty_cache()


def silhouette_axis(views, masks, previous, local_axis):
    normals, offsets = [], []
    pivot = previous[:3, 3]
    prior_direction = previous[:3, :3] @ local_axis
    for key, view in views.items():
        y, x = np.nonzero(masks[key])
        if len(x) < 80:
            continue
        xy = np.column_stack((x, y))
        center = np.median(xy, axis=0)
        _, axes = np.linalg.eigh(np.cov(xy.T))
        camera = view['camera']
        rays = camera.unproject(center+np.array([[-12], [12]])*axes[:, 1], [1., 1.])-camera.world_from_camera[:3, 3]
        normal = np.cross(*rays)
        normal /= np.linalg.norm(normal)
        normals.append(normal)
        offsets.append(normal @ camera.world_from_camera[:3, 3])
    if len(normals) < 2:
        return previous
    _, _, vectors = np.linalg.svd(normals)
    direction = vectors[-1]
    if direction @ prior_direction < 0:
        direction = -direction
    axis = np.cross(prior_direction, direction)
    correction = Rotation.from_rotvec(axis*np.arctan2(np.linalg.norm(axis), prior_direction @ direction)/
                                      max(1e-8, np.linalg.norm(axis))).as_matrix()
    result = previous.copy()
    result[:3, :3] = correction @ previous[:3, :3]
    result[:3, 3] = np.linalg.lstsq([*normals, direction], [*offsets, direction @ pivot], rcond=None)[0]
    if np.linalg.norm(result[:3, 3]-pivot) > .15:
        return previous
    return result


def consistent_depth(views, masks):
    """Reject depth samples on the background behind the tool's RGB silhouette."""
    usable = {key: cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
              for key, mask in masks.items() if mask.sum() >= 80}
    if len(usable) < 2:
        return views
    result = {}
    for key, view in views.items():
        depth = view['depth'].copy()
        points, pixels = view['camera'].cloud(depth, masks[key], stride=1)
        accepted = np.zeros(len(points), bool)
        for other, expanded in usable.items():
            if key == other:
                continue
            uv, z = views[other]['camera'].project(points)
            xy = np.rint(uv).astype(int)
            inside = (z > .02) & np.all((xy >= 0) & (xy < expanded.shape[::-1]), axis=1)
            x, y = xy[inside].T
            accepted[inside] |= expanded[y, x] > 0
        x, y = pixels[~accepted].T
        depth[y, x] = 0
        result[key] = {**view, 'depth': depth}
    return result


def fit_tool(pipeline, target):
    name = target['id']
    asset = pipeline.state['assets'][name]
    mesh = Mesh.load(pipeline.root/asset['mesh'])
    reference_views = pipeline.session.read(pipeline.reference)
    masks = pipeline.masks_at(pipeline.reference, name)
    pose = np.asarray(asset['reference_pose'])
    _, axes = np.linalg.eigh(np.cov(mesh.vertices.T))
    longitudinal = axes[:, -1]
    silhouette = silhouette_axis(reference_views, masks, pose, longitudinal)
    reference_depth = consistent_depth(reference_views, masks)
    vertices, initial_pose, reference_quality = refine_object(SurfaceFit(reference_depth, masks, stride=1, min_pixels=80),
        mesh, [pose, silhouette], {}, pipeline.session.cameras, fit_shape=True, yaw_axis=pose[:3, :3] @ longitudinal)
    mesh = Mesh(vertices, mesh.faces, mesh.colors, mesh.source)
    mesh.save(pipeline.root/f'assets/{name}_registered.npz')
    pipeline.state['assets'][name] = {**asset, 'mesh': f'assets/{name}_registered.npz',
                                      'reference_pose': initial_pose.tolist(), 'reference_refinement': reference_quality}
    tracker = RGBFeatureTracker(reference_views, masks, initial_pose)
    pose = initial_pose
    poses = pipeline.root/'poses.jsonl'
    rows = [json.loads(line) for line in poses.read_text().splitlines()]
    for row in rows:
        index = row['frame_index']
        views = pipeline.session.read(index)
        masks = pipeline.masks_at(index, name)
        observations = {}
        if index == pipeline.reference:
            fitted, quality = pose, reference_quality
        else:
            matches, rgb = tracker.match(views, masks)
            clean_views = consistent_depth(views, masks)
            seeds = [pose, silhouette_axis(views, masks, pose, longitudinal)]
            if rgb is not None:
                seeds.append(rgb)
            try:
                center = np.median(masked_cloud(clean_views, masks, stride=1), axis=0)
                depth = seeds[1].copy()
                direction = depth[:3, :3] @ longitudinal
                depth[:3, 3] += direction*((center-depth[:3, 3]) @ direction)
                seeds.append(depth)
            except ValueError:
                pass
            _, fitted, quality = refine_object(SurfaceFit(clean_views, masks, stride=1, min_pixels=80), mesh, seeds, matches,
                                               pipeline.session.cameras)
            observations = {key: (transform(points, fitted), pixels, weight) for key, (points, pixels, weight) in matches.items()}
        path = pipeline.root/'frames'/f'{index:06d}.json'
        frame = read_json(path)
        frame['meshes'] = [item for item in frame['meshes'] if item['id'] != name]
        vertices = transform(mesh.vertices, fitted)
        cameras = pipeline.render_comparisons(index, name, views, masks, vertices, mesh.faces, mesh.colors, observations)
        supported = [key for key, values in cameras.items() if masks[key].sum() >= 80 and (values['silhouette_iou'] or 0) >= .16]
        quality = {**quality, 'source': mesh.source, 'supporting_views': supported}
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files if not key.startswith(name+'_')}
        if len(supported) >= 2:
            quality['status'] = 'tool_rgbd_fit'
            pose = fitted
            frame['meshes'].append({'id': name, 'kind': 'object', 'source': mesh.source})
            arrays.update({f'{name}_vertices': vertices.astype(np.float32), f'{name}_faces': mesh.faces, f'{name}_colors': mesh.colors})
            row['objects'][name] = {'T_world_from_object': fitted.tolist(), 'quality': quality}
        else:
            quality['status'] = 'insufficient_pose_evidence'
            row['objects'].pop(name, None)
        frame['metrics'][name] = {**quality, 'cameras': cameras}
        write_json(path, frame)
        np.savez_compressed(path.with_suffix('.npz'), **arrays)
        print(f'Frame {index}: {quality["status"]}, {supported}', flush=True)
    poses.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows), encoding='utf-8')


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('--no-publish', action='store_true')
    parser.add_argument('--refit', action='store_true', help='Reuse the masks and generated mesh to repeat pose fitting')
    args = parser.parse_args()
    spec = read_json(args.spec)
    base_file = Path(spec['source_config'])
    base = read_json(base_file)
    name, target = spec['run'], spec['target']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name == base['run'] or any(t['id'] == target['id'] for t in base['targets']):
        parser.error('Use a new run name and target ID')
    source = base_file.parent
    state = read_json(source/'run.json')
    if state['stages']['fit']['status'] != 'complete':
        parser.error('The source fit must be complete')
    output = source.with_name(name)
    config = {**base, 'run': name, 'targets': [target, *base['targets']], 'tool_spec': spec}
    if (output/'config.json').exists() and read_json(output/'config.json') != config:
        parser.error('The output run uses another config')
    if not (output/'run.json').exists():
        shutil.copytree(source, output, dirs_exist_ok=True, ignore=shutil.ignore_patterns('run.json', 'config.json'))
        state.update(id=name, targets=config['targets'], parent_run=base['run'])
        write_json(output/'config.json', config)
        write_json(output/'run.json', state)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    cv2.setRNGSeed(42)
    pipeline = Pipeline(output/'config.json')
    try:
        for stage, function in (('tool_segment', lambda: segment_tool(pipeline, spec)),
                                ('tool_mesh', lambda: pipeline.mesh([target])),
                                ('tool_fit', lambda: fit_tool(pipeline, target))):
            refit = args.refit and stage in {'tool_mesh', 'tool_fit'}
            if refit or pipeline.state['stages'].get(stage, {}).get('status') != 'complete':
                pipeline.stage(stage, function)
        if not args.no_publish:
            write_json(pipeline.folder/'analysis/latest.json', {'run': name})
    finally:
        pipeline.close()


if __name__ == '__main__':
    main()
