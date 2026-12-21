"""Track the left and right hand independently across a synchronized camera group."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass

import numpy as np

from .multiview import PALM, fuse_landmarks, matching_frame
from .pose import HandTracker, anchor_pose, match_palms
from .sources import Frame


SIDES = ('left', 'right')


@dataclass
class HandObservation:
    slot: str
    frame: Frame
    side: str
    pixels: np.ndarray
    points: np.ndarray
    anchored: bool
    targets: np.ndarray | None = None
    views: int = 1


@dataclass
class TrackingResult:
    hands: dict[str, HandObservation]
    landmarks_by_view: dict
    timestamp: float


def next_mesh_hand(hands, sent, last_side, now, max_age=.35):
    """Alternate visible hands and only send a fresh reference frame for each one."""
    order = SIDES[::-1] if last_side == 'left' else SIDES
    for side in order:
        hand = hands.get(side)
        if hand is not None and now - hand.frame.timestamp <= max_age:
            key = hand.slot, hand.frame.number, hand.frame.timestamp
            if sent.get(side) != key:
                sent[side] = key
                return hand
    return None


def fuse_hands(primary, frames, detections, multiview):
    hands = {}
    for side in SIDES:
        visible = [slot for slot, frame in frames.items()
                   if side in detections[slot] and abs(frame.timestamp - frames[primary].timestamp) <= .12]
        if not visible:
            continue
        slot = primary if primary in visible else max(
            visible, key=lambda key: (frames[key].calibrated, frames[key].depth is not None, frames[key].timestamp))
        reference = frames[slot]
        pixels, local = detections[slot][side]
        points, anchored = anchor_pose(pixels, local, reference.depth, reference.camera)
        observation = HandObservation(slot, reference, side, pixels, points, anchored)
        if multiview:
            other_views = [(frames[key], detections[key][side][0]) for key in visible
                           if key != slot and matching_frame(reference, [frames[key]]) is not None]
            if other_views:
                fused = fuse_landmarks(reference, other_views, pixels, points, anchored)
                if fused is not None:
                    observation.points, observation.targets, observation.views = fused
                    observation.anchored = True
        hands[side] = observation
    overlays = {slot: (frames[slot], {side: hand[0] for side, hand in detected.items()})
                for slot, detected in detections.items() if detected}
    return TrackingResult(hands, overlays, frames[primary].timestamp)


def align_view_hands(frame, detected, board_history):
    """Use recent calibrated motion to reconcile side labels between cameras."""
    if not frame.calibrated or frame.camera is None or not detected or not board_history:
        return detected
    references = {}
    height, width = frame.rgb.shape[:2]
    for side in SIDES:
        samples = [hands[side] for hands in board_history if side in hands]
        if not samples:
            continue
        hand = samples[-1]
        elapsed = frame.timestamp - hand.frame.timestamp
        if not -.04 <= elapsed <= .20:
            continue
        palm = hand.points[PALM]
        if len(samples) == 2:
            older = samples[0]
            interval = hand.frame.timestamp - older.frame.timestamp
            if .01 <= interval <= .20:
                shift = (palm - older.points[PALM]).mean(axis=0)
                speed = np.linalg.norm(shift) / interval
                if speed <= 1.2:
                    palm = palm + shift * (np.clip(elapsed, -.04, .09) / interval)
        projected, depth = frame.camera.project(palm)
        if np.all(depth > .05) and np.all((projected >= 0) & (projected < [width, height])):
            references[side] = projected, .036 + .10 * abs(elapsed)
    entries = list(detected.items())
    assignments = match_palms([(side, pixels) for side, (pixels, _) in entries],
                              references, np.hypot(width, height))
    if not assignments:
        return detected
    aligned = {side: entries[index][1] for index, side in assignments.items()}
    for index, (side, hand) in enumerate(entries):
        if index not in assignments:
            aligned.setdefault(side, hand)
    return aligned


class MultiHandTracker:
    def __init__(self, checkpoint):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.checkpoint = checkpoint
        self.trackers = {}
        self.history = {}
        self.timestamps = {}
        self.board_history = deque(maxlen=2)
        self.epoch = None
        self.workers = ThreadPoolExecutor(max_workers=5, thread_name_prefix='hand-view')

    def detect(self, slot, frame):
        if slot not in self.trackers:
            self.trackers[slot] = HandTracker(self.checkpoint, 'auto', 640)
            self.history[slot] = deque(maxlen=4)
        history = self.history[slot]
        key = frame.number, frame.timestamp
        for sample, hands in history:
            if sample == key:
                return hands
        stamp = max(self.timestamps.get(slot, -1) + 1, round(frame.timestamp * 1000))
        self.timestamps[slot] = stamp
        hands = self.trackers[slot].predict_all(frame.rgb, stamp)
        history.append((key, hands))
        return hands

    def observe(self, primary, frames, multiview, *, epoch=None):
        if epoch != self.epoch:
            self.board_history.clear()
            self.epoch = epoch
        jobs = {slot: self.workers.submit(self.detect, slot, frame) for slot, frame in frames.items()
                if slot != primary}
        try:
            detections = {primary: self.detect(primary, frames[primary])}
        finally:
            wait(jobs.values())
        detections.update({slot: job.result() for slot, job in jobs.items()})
        if multiview:
            detections = {slot: align_view_hands(frames[slot], detected, self.board_history)
                          for slot, detected in detections.items()}
        result = fuse_hands(primary, frames, detections, multiview)
        if multiview:
            self.board_history.append({side: hand for side, hand in result.hands.items()
                                       if hand.anchored and hand.frame.calibrated})
        return result

    def close(self):
        self.workers.shutdown(cancel_futures=True)
        for tracker in self.trackers.values():
            tracker.close()
