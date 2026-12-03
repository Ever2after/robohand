"""Correct visible needle-holder rings from native-resolution synchronized crops."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .refine_tool_roll import AXIS, ring_positions
from .ring_masks import corroborate, merge, rings
from .session import Session
from .tool_silhouettes import NeedleHolderGeometry, Pose, pose_at

MASKS = 'seven-view-masks'
LAYOUT = 'seven-view-layout.json'
TARGET = 'needle_holder'
MODEL = None
CAMERAS = None
TRACK = None
BUNDLE = None
NATIVE = None
CONFIG = None
PLANS = None


def init_worker(session, track, bundle, native, config, plans):
    global MODEL, CAMERAS, TRACK, BUNDLE, NATIVE, CONFIG, PLANS
    cv2.setNumThreads(1)
    MODEL = NeedleHolderGeometry()
    CAMERAS = Session(session).cameras
    TRACK, BUNDLE, NATIVE, CONFIG, PLANS = track, bundle, native, config, plans


def projection(camera, index, offset):
    pose = pose_at(TRACK['anchors'], index, TRACK['max_gap_frames'])
    if pose is None:
        return np.empty((0, 3))
    sweep = []
    for degrees in (0, *range(-180, 180, 15)):
        rotation = pose.rotation * Rotation.from_rotvec(np.radians(degrees) * AXIS)
        MODEL.world_vertices(Pose(pose.position, rotation, pose.opening))
        center, inner, _ = ring_positions(MODEL)
        pixels = camera.project(center)
        radius = np.linalg.norm(camera.project(inner) - pixels[:, None], axis=2).max(axis=1)
        sweep.extend(np.column_stack((pixels - offset, radius)))
    return np.asarray(sweep)


@lru_cache(maxsize=8)
def archive(camera, target):
    return np.load(BUNDLE / MASKS / f'{camera}-{target}.npz', allow_pickle=False)


def coordinates(config, key):
    return config.get('frame_crops', {}).get(key, config)


def native_mask(camera, key, target, roi, config):
    x, y, side = roi
    ox, oy = config['origin']
    sx, sy = config['scale']
    transform = np.array([[1 / sx, 0, ox - x], [0, 1 / sy, oy - y]])
    mask = archive(camera, target)[key].astype(np.uint8)
    return cv2.warpAffine(mask, transform, (side, side), flags=cv2.INTER_NEAREST).astype(bool)


def native_crop(name, key, config):
    preferred = config.get('frame_crops', {}).get(key, {}).get('native_roi')
    index = int(key)
    options = [(n, plan['indices'].index(index), plan['roi']) for n, plan in enumerate(PLANS[name])
               if index in plan['indices']]
    if not options:
        return None, None
    def matches(option):
        x, y, side = option[2]
        return [x, y, x + side, y + side] == preferred
    window, ordinal, roi = next((item for item in options if matches(item)), options[0])
    patch = NATIVE / name / f'{window:03d}' / f'{ordinal:05d}.jpg'
    image = cv2.imread(str(patch))
    if image is None or image.shape[:2] != (roi[2], roi[2]):
        raise ValueError(f'Invalid native crop {patch}')
    return image, roi


def detect(job):
    name, key = job
    config = CONFIG[name]
    image, roi = native_crop(name, key, config)
    if image is None:
        return name, key, []
    projected = projection(CAMERAS[name], int(key), np.asarray(roi[:2]))
    if not len(projected):
        return name, key, []
    xy = projected[:, :2]
    pad = 2.1 * np.median(projected[:, 2]) + 30
    start = np.maximum(0, np.floor(xy.min(axis=0) - pad).astype(int))
    end = np.minimum(roi[2], np.ceil(xy.max(axis=0) + pad).astype(int))
    if min(end - start) < 32:
        return name, key, []
    x0, y0 = start
    x1, y1 = end
    grid = np.s_[y0:y1, x0:x1]
    crop = coordinates(config, key)
    prior = native_mask(name, key, TARGET, roi, crop)
    hand = native_mask(name, key, 'hands', roi, crop)
    projected[:, :2] -= start
    found = rings(image[grid], prior[grid], hand[grid], projected)
    base = np.asarray(roi[:2]) + start
    result = [dict(center=(r.center + base).tolist(), inner=(r.inner + base).tolist(),
                   outer=(r.outer + base).tolist(), score=r.score, rgb_score=r.rgb_evidence,
                   coverage=r.coverage, origin=r.origin) for r in found]
    return name, key, result


def apply(bundle, output, config, proposals):
    masks = output / MASKS
    masks.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, camera in config.items():
        tool = bundle / MASKS / f'{name}-{TARGET}.npz'
        hand = bundle / MASKS / f'{name}-hands.npz'
        copyfile(hand, masks / hand.name)
        if not proposals.get(name):
            copyfile(tool, masks / tool.name)
            continue
        with np.load(tool, allow_pickle=False) as source:
            corrected = dict(source)
        changes = []
        for key, found in proposals[name].items():
            prior = corrected[key].astype(bool)
            c = coordinates(camera, key)
            result = merge(prior, found, c['origin'], c['scale'])
            count = int(np.count_nonzero(prior != result))
            if count:
                corrected[key] = result.astype(np.uint8)
                changes.append(count)
        np.savez_compressed(masks / tool.name, **corrected)
        counts[name] = {'frames_modified': len(changes), 'mask_pixels_changed': sum(changes)}
    for file in (LAYOUT, 'seven-view-seed.json', 'seven-view-validation.json'):
        if (bundle / file).is_file():
            copyfile(bundle / file, output / file)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('trajectory', type=Path, help='Pose seed without hand-labeled ring cues')
    parser.add_argument('bundle', type=Path, help='Synchronized SAM tool and hand masks with their crop coordinates')
    parser.add_argument('crops', type=Path, help='Per-camera native crops saved as numbered video windows')
    parser.add_argument('plans', type=Path, help='Per-camera JSON listing native crop windows and their frame indices')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or args.out.resolve() == args.bundle.resolve():
        parser.error('Use a separate output directory and at least one worker')
    session = Session(args.session)
    layout = json.loads((args.bundle / LAYOUT).read_text())
    config = layout['cameras']
    source = json.loads(args.trajectory.read_text())
    times = layout['times']
    if source['frames'] != len(times) or not np.allclose(source['time_s'], [times[0], times[-1]]):
        parser.error('The pose and SAM masks must use the same timeline')
    plan = {name: json.loads((args.plans / f'{name}.json').read_text()) for name in config
            if name in session.cameras and session.cameras[name].kind == 'webcam'}
    jobs = []
    for name in plan:
        with np.load(args.bundle / MASKS / f'{name}-{TARGET}.npz', allow_pickle=False) as labels:
            jobs.extend((name, key) for key in sorted(labels.files))
    tracks = {name: {} for name in plan}
    inputs = (args.session, source['tools'][TARGET], args.bundle, args.crops, config, plan)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=inputs) as pool:
        for name, key, candidates in pool.map(detect, jobs, chunksize=3):
            if candidates:
                tracks[name][key] = candidates
    proposals = corroborate(tracks, session.cameras)
    changes = apply(args.bundle, args.out, config, proposals)
    (args.out / 'ring-detections.json').write_text(json.dumps(proposals, separators=(',', ':')) + '\n')
    (args.out / 'ring-mask-changes.json').write_text(json.dumps(changes, indent=2) + '\n')
    print(f'Modified {sum(row["frames_modified"] for row in changes.values())} of {len(jobs)} webcam masks')


if __name__ == '__main__':
    main()
