"""Compare photo-generated meshes as alternatives on the same RGB-D replay frames."""
import argparse
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np

from ..motion.add_tool import consistent_depth
from ..motion.capture_pose import (MIN_VIEW_OVERLAP, NeedleHolderProfile, PadTexture, feature_cost, fit_needle_holder,
                                   rotate_pose, temporal_cost)
from ..motion.geometry import transform
from ..motion.objects import Mesh, RGBFeatureTracker
from ..motion.pipeline import Pipeline, read_json, write_json
from ..motion.surface_fit import SurfaceFit, refine_object
from .evaluate_capture_meshes import register_mesh


def prepare_replay(source, run):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', run) or run == source.root.name:
        raise ValueError(f'Invalid output analysis ID: {run!r}')
    destination = source.root.with_name(run)
    cfg = {**source.config, 'run': run}
    previous = destination/'config.json'
    if previous.exists() and read_json(previous) != cfg:
        raise ValueError(f'A different run already uses {destination}')
    state = {**source.state, 'id': run, 'parent_run': source.state['id'], 'available_frames': []}
    state['stages'] = {**state['stages'], 'fit': {'status': 'running'}}
    write_json(destination/'run.json', state)
    shutil.copytree(source.root, destination, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('config.json', 'run.json', 'sam3d_inputs', 'tool_images'))
    write_json(previous, cfg)
    return Pipeline(previous)


def compare_replay(source, pipeline, root, targets, mode, grip_hand):
    prior = [json.loads(line) for line in (source.root/'poses.jsonl').read_text().splitlines()]
    rows = [{**row, 'objects': row['objects'].copy()} for row in prior]
    reference_row = next((row for row in prior if row['frame_index'] == source.reference), None)
    if reference_row is None or not set(targets).issubset(reference_row['objects']):
        raise ValueError('The source replay needs fitted targets at the reference frame')
    report = []
    for target, group in targets.items():
        donor = Mesh.load(root/group/f'{mode}.glb').simplified()
        donor.source = 'SAM_3D_Objects_capture' if mode == 'single' else 'MV_SAM3D_capture'
        initial_views = source.session.read(source.reference)
        masks = source.masks_at(source.reference, target)
        tool = target == 'needle_holder'
        initial_depth = consistent_depth(initial_views, masks) if tool else initial_views
        world = register_mesh(donor, initial_depth, masks)
        center = world.mean(axis=0)
        mesh = Mesh(world-center, donor.faces, donor.colors, donor.source)
        source_pose = np.asarray(reference_row['objects'][target]['T_world_from_object'])
        if tool:
            source_profile = NeedleHolderProfile(Mesh.load(source.root/source.state['assets'][target]['mesh']))
            mesh.vertices *= source_profile.length/NeedleHolderProfile(mesh).length
            profile = NeedleHolderProfile(mesh)
            reference_pose = profile.aligned_pose(source_profile, source_pose)
            opening = 0.
        else:
            reference_pose = np.eye(4)
            reference_pose[:3, 3] = center
            normal = np.linalg.eigh(np.cov(mesh.vertices.T))[1][:, 0]
            appearance = PadTexture(mesh, initial_views, masks)
            hypotheses = [rotate_pose(reference_pose, normal, angle) for angle in (0, -8, 8, 172, 180, 188)]
            surface = SurfaceFit(initial_depth, masks, stride=2, min_pixels=80)
            _, oriented, _ = refine_object(
                surface, mesh, hypotheses, {}, {}, starts=3,
                pose_cost=lambda pose: -1.5*appearance.score(pose))
            fitted, reference_pose, reference_quality = refine_object(
                SurfaceFit(initial_depth, masks, stride=1, min_pixels=80), mesh, [oriented], {}, {},
                fit_shape=True, pose_cost=lambda pose: temporal_cost(pose, oriented))
            reference_quality['texture_correlation'] = appearance.score(oriented)
            mesh = Mesh(fitted, mesh.faces, mesh.colors, mesh.source)
            tracker = RGBFeatureTracker(initial_views, masks, reference_pose)
        mesh_path = f'assets/{target}_capture.npz'
        mesh.save(pipeline.root/mesh_path)
        old_ref = np.linalg.inv(source_pose)
        source_anchors = {row['frame_index']: np.asarray(row['objects'][target]['T_world_from_object']) @ old_ref @ reference_pose
                          for row in prior if target in row['objects']}
        pipeline.state['assets'][target] = {**pipeline.state['assets'][target], 'mesh': mesh_path, 'source': mesh.source,
                                            'reference_pose': reference_pose.tolist(), 'faces': len(mesh.faces)}
        previous = None
        for row in rows:
            index = row['frame_index']
            views = pipeline.session.read(index)
            masks = pipeline.masks_at(index, target)
            depth = consistent_depth(views, masks) if tool else views
            path = pipeline.root/'frames'/f'{index:06d}'
            metadata = read_json(path.with_suffix('.json'))
            with np.load(path.with_suffix('.npz'), allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files if not key.startswith(target+'_')}
            seeds = [reference_pose if previous is None else previous]
            if index != source.reference and index in source_anchors:
                seeds.append(source_anchors[index])
            elif tool and index not in source_anchors:
                # Use the closest source poses on either side as seeds through a missed detection.
                for nearby in (max((i for i in source_anchors if i < index), default=None),
                               min((i for i in source_anchors if i > index), default=None)):
                    if nearby is not None:
                        seeds.append(source_anchors[nearby])
            matches = {}
            model = mesh
            if tool:
                hand = arrays.get(f'{grip_hand}_joints') if grip_hand else None
                wrist = hand[0] if hand is not None and len(hand) and np.isfinite(hand[0]).all() else None
                model, pose, quality = fit_needle_holder(profile, views, depth, masks, seeds, previous, opening, wrist)
                quality['handle_direction_margin_mm'] = None
                if wrist is not None:
                    tip, handles = transform(np.array([profile.tip, profile.handles]), pose)
                    quality['handle_direction_margin_mm'] = float(1000*(np.linalg.norm(tip-wrist)-np.linalg.norm(handles-wrist)))
            elif index == source.reference:
                pose, quality = reference_pose, reference_quality
            else:
                matches, rgb_seed = tracker.match(views, masks)
                if rgb_seed is not None:
                    seeds.append(rgb_seed)

                def pad_cost(candidate):
                    return temporal_cost(candidate, seeds[0])+feature_cost(candidate, matches, pipeline.session.cameras)

                _, pose, quality = refine_object(SurfaceFit(depth, masks, stride=2, min_pixels=80), mesh,
                                                 seeds, matches, pipeline.session.cameras, starts=2,
                                                 pose_cost=pad_cost, match_weight=.75)
            vertices = transform(model.vertices, pose)
            observations = {key: (transform(points, pose), pixels, weight) for key, (points, pixels, weight) in matches.items()}
            cameras = pipeline.render_comparisons(index, target, views, masks, vertices, mesh.faces, mesh.colors, observations)
            supporting = [key for key, metrics in cameras.items()
                          if masks[key].sum() >= 80 and (metrics['silhouette_iou'] or 0) >= MIN_VIEW_OVERLAP]
            use = len(supporting) >= 2
            status = ('tool_rgbd_fit' if tool else 'rgbd_refined') if use else 'insufficient_pose_evidence'
            quality = {**quality, 'source': mesh.source, 'status': status, 'supporting_views': supporting}
            recovered_views = metadata['metrics'].get(target, {}).get('recovered_mask_views', [])
            if recovered_views:
                quality['recovered_mask_views'] = recovered_views
            metadata['meshes'] = [item for item in metadata['meshes'] if item['id'] != target]
            if use:
                previous = pose
                if tool:
                    opening = quality['handle_opening_delta_deg']
                    if index == source.reference:
                        pipeline.state['assets'][target]['reference_pose'] = pose.tolist()
                metadata['meshes'].append({'id': target, 'kind': 'object', 'source': mesh.source})
                arrays.update({f'{target}_vertices': vertices.astype(np.float32), f'{target}_faces': mesh.faces,
                               f'{target}_colors': mesh.colors})
                row['objects'][target] = {'T_world_from_object': pose.tolist(), 'quality': quality}
            else:
                row['objects'].pop(target, None)
            metadata['metrics'][target] = {**quality, 'cameras': cameras}
            write_json(path.with_suffix('.json'), metadata)
            np.savez_compressed(path.with_suffix('.npz'), **arrays)
            report.append({'index': index, 'target': target, 'accepted': use, 'quality': quality, 'cameras': cameras,
                           'mask_pixels': {key: int(mask.sum()) for key, mask in masks.items()}})
            print(mode, target, index, supporting, quality, flush=True)
    (pipeline.root/'poses.jsonl').write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows))
    pipeline.state['available_frames'] = source.state['available_frames']
    write_json(root/f'replay_{pipeline.state["id"]}_metrics.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('mode', choices=('single', 'multi'))
    parser.add_argument('--run', help='Output replay analysis ID')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = read_json(args.spec)
    replay = config['replay']
    root = Path(config['output_directory'])
    source = Pipeline(replay['source_config'])
    try:
        output = prepare_replay(source, args.run or f'capture_{args.mode}_pose_v2')
        try:
            output.stage('fit', lambda: compare_replay(source, output, root, replay['targets'], args.mode, replay.get('grip_hand')))
        finally:
            output.close()
    finally:
        source.close()


if __name__ == '__main__':
    main()
