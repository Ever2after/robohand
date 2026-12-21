"""Measure bimanual tracking and Tesollo self-collision on a recorded session."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPException
import json
from pathlib import Path
import time

import av
import cv2
import mujoco
import numpy as np

from robohand.calibration.intrinsics import scaled
from robohand.cameras.extra import D435_SLOTS, WEBCAM_SLOTS
from robohand.motion.geometry import Camera
from robohand.paths import DATA_ROOT
from robohand.recon.session import Session
from robohand.replay.geometry import camera_rays

from .collision import COLLISION_CLEARANCE_M, SelfCollision
from .remote_mesh import MeshClient
from .retarget import PINCH_WEIGHT, Retargeter
from .sources import Frame
from .tracking import MultiHandTracker, SIDES, next_mesh_hand


def video_frames(path, wanted, pixel_format):
    """Decode in order with bounded decoder threads, converting only sampled indices."""
    last = max(wanted)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for index, frame in enumerate(container.decode(stream)):
            if index in wanted:
                yield index, frame.to_ndarray(format=pixel_format)
            if index == last:
                break


def samples(session, slots, reference, start, count, step):
    primary = session.cameras[reference]
    indices = np.flatnonzero(primary.frames >= start)[:count * step:step]
    if not len(indices):
        raise ValueError('No reference frames in the requested range')
    times = primary.times[indices]
    streams = {}
    with ExitStack() as stack:
        for slot in slots:
            track = session.cameras[slot]
            positions = indices if slot == reference else track.frames_at(times)
            numbers = track.frames[positions]
            wanted = set(numbers)
            rgb = video_frames(track.video, wanted, 'rgb24')
            stack.callback(rgb.close)
            entry = session.calibration['cameras'][slot]
            info = session.info.get('devices', {}).get(slot, {})
            intr = info['color_intrinsics'] if track.kind == 'realsense' else entry['intrinsics']
            raw = session.folder / f'{slot}_depth_raw.mkv'
            depth = video_frames(raw, wanted, 'gray16le') if raw.is_file() and 'depth_scale_m' in info else None
            if depth is not None:
                stack.callback(depth.close)
            streams[slot] = recorded_view(track, positions, rgb, depth, intr, info)
        for t, frames in zip(times, zip(*streams.values())):
            yield float(t), dict(zip(streams, frames))


def recorded_view(track, positions, rgb, depth, intr, info):
    frame = None
    camera = None
    for pos in positions:
        number = int(track.frames[pos])
        if frame is None or number != frame.number:
            rgb_number, image = next(rgb)
            if rgb_number != number:
                raise ValueError(f'{track.name}: RGB frame indexing changed')
            h, w = image.shape[:2]
            size = (round(w * min(1, 640 / w)), round(h * min(1, 640 / w)))
            if image.shape[1::-1] != size:
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            if camera is None:
                preview = scaled(intr, size)
                camera = Camera(track.name, preview, np.linalg.inv(track.T_cam_board), camera_rays(preview))
            depth_m = None
            if depth is not None:
                depth_number, raw = next(depth)
                if depth_number != number:
                    raise ValueError(f'{track.name}: depth frame indexing changed')
                raw = cv2.resize(raw, size, interpolation=cv2.INTER_NEAREST_EXACT)
                depth_m = raw.astype(np.float32) * info['depth_scale_m']
                depth_m[raw == 65535] = 0
            frame = Frame(number, float(track.times[pos]), image, depth_m, camera, True)
        yield frame


class RetargetAudit:
    """Retarget recorded hands and score the result: segment direction error against the
    human hand, the gap left between robot fingertips during full pinches, and collisions
    of the poses and of the moves between them."""

    def __init__(self, side, clearance):
        self.robot = Retargeter(side, clearance=clearance)
        self.angles = []
        self.pinch_gaps = []
        self.audit = mujoco.MjData(self.robot.model)
        self.collision = SelfCollision(self.robot.model)
        self.timings = []
        self.collisions = 0
        self.path_collisions = 0
        self.min_distance = .015

    def step(self, points):
        goal = self.robot.goal(points)
        previous = self.robot.data.qpos.copy()
        start = time.perf_counter()
        self.robot.solve(goal)
        self.timings.append((time.perf_counter() - start) * 1000)
        self.angles.append(np.rad2deg(self.robot.error(goal)))
        tips = self.robot.tips
        for finger, _, weight in goal.pinches:
            if weight >= PINCH_WEIGHT:
                self.pinch_gaps.append(1000 * mujoco.mj_geomDistance(
                    self.robot.model, self.robot.data, tips[0], tips[finger], .1, None))
        self.collisions += self.collision.minimum_distance(self.robot.data) < 0
        delta = self.robot.data.qpos - previous
        # Use a finer interpolation than the online guard to audit the published motion.
        steps = max(1, int(np.ceil(np.max(np.abs(delta)) / .006)))
        distances = []
        for index in range(1, steps + 1):
            self.audit.qpos[:] = previous + delta * (index / steps)
            mujoco.mj_kinematics(self.robot.model, self.audit)
            distances.append(self.collision.minimum_distance(self.audit))
        self.path_collisions += min(distances) < 0
        self.min_distance = min(self.min_distance, *distances)

    def summary(self):
        return dict(poses=len(self.angles), colliding_poses=int(self.collisions),
                    colliding_transitions=int(self.path_collisions), min_clearance_mm=round(self.min_distance * 1000, 3),
                    segment_angle_deg=percentiles(self.angles),
                    full_pinches=len(self.pinch_gaps), pinch_gap_mm=percentiles(self.pinch_gaps),
                    solve_ms=percentiles(self.timings))


def percentiles(values):
    return np.round(np.percentile(values, [50, 95]), 2).tolist() if values else []


def evaluate(args):
    session = Session(args.session)
    slots = args.cameras or [slot for slot in (*D435_SLOTS, *WEBCAM_SLOTS) if slot in session.cameras]
    if not slots:
        slots = list(session.cameras)
    if not slots or set(slots) - session.cameras.keys():
        raise ValueError(f'Choose recorded cameras from {", ".join(session.cameras)}')
    reference = args.reference or slots[0]
    if reference not in slots:
        raise ValueError('--reference must be in --cameras')
    tracker = MultiHandTracker(args.checkpoint)
    retarget = {side: RetargetAudit(side, COLLISION_CLEARANCE_M) for side in SIDES}
    counts = Counter()
    views = {side: Counter() for side in SIDES}
    trace = []
    mesh_stats = {side: [] for side in SIDES}
    failures = []
    sent = {}
    last = None
    pending = None
    requests = 0
    try:
        with ExitStack() as stack:
            client = MeshClient(args.mesh_api) if args.mesh_api else None
            if client is not None:
                stack.callback(client.close)
                worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))

            def consume(future):
                try:
                    result = future.result()
                    mesh_stats[result.side].append([result.roundtrip_ms, result.server_ms, result.views])
                except (OSError, ValueError, HTTPException) as error:
                    failures.append(str(error))

            for timestamp, frames in samples(session, slots, reference, args.start_frame, args.frames, args.step):
                start = time.perf_counter()
                result = tracker.observe(reference, frames, True)
                trace.append((time.perf_counter() - start) * 1000)
                counts['frames'] += 1
                counts['both'] += len(result.hands) == 2
                for side, hand in result.hands.items():
                    counts[side] += 1
                    views[side][hand.views] += 1
                    counts['alternate_reference'] += hand.slot != reference
                    try:
                        retarget[side].step(hand.points)
                    except ValueError:
                        counts['retarget_rejected'] += 1
                if pending is not None and pending.done():
                    consume(pending)
                    pending = None
                if client is not None and pending is None and requests < args.mesh_requests:
                    hand = next_mesh_hand(result.hands, sent, last, timestamp)
                    if hand is not None:
                        last = hand.side
                        requests += 1
                        pending = worker.submit(client.predict, hand.frame, hand.pixels, hand.side,
                                                targets=hand.targets, views=hand.views)
            if pending is not None:
                consume(pending)
    finally:
        tracker.close()
    return dict(cameras=slots, reference=reference, counts=dict(counts), views=views,
                tracking_ms=percentiles(trace), meshes=mesh_stats, mesh_errors=failures,
                retarget={side: audit.summary() for side, audit in retarget.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--cameras', nargs='+')
    parser.add_argument('--reference')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--step', type=int, default=2)
    parser.add_argument('--checkpoint', type=Path, default=DATA_ROOT / 'models/mediapipe/hand_landmarker.task')
    parser.add_argument('--mesh-api')
    parser.add_argument('--mesh-requests', type=int, default=12)
    args = parser.parse_args()
    if args.start_frame < 0 or args.frames < 1 or args.step < 1 or args.mesh_requests < 0:
        parser.error('Expected a nonnegative start frame and positive sampling parameters')
    cv2.setNumThreads(1)
    print(json.dumps(evaluate(args), indent=2))


if __name__ == '__main__':
    main()
