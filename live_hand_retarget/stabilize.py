"""Causal stabilization of independently tracked hands for live previews and IK."""

from dataclasses import dataclass, replace

import numpy as np

from .multiview import PALM
from .tracking import HandObservation, SIDES


HOLD_S = .20


@dataclass
class _Track:
    raw: HandObservation
    pose: HandObservation
    candidate: HandObservation | None = None


def _palm(points):
    return np.median(points[PALM], axis=0)


def _board_pose(hand):
    return hand.anchored and hand.frame.calibrated


def _blend(dt, speed, minimum_hz, gain):
    cutoff = minimum_hz + gain * min(speed, 1.)
    return 1. - np.exp(-2. * np.pi * dt * cutoff)


class PoseStabilizer:
    def __init__(self):
        self.tracks = {}

    def clear(self):
        self.tracks.clear()

    def update(self, hands, timestamp):
        for side in SIDES:
            track = self.tracks.get(side)
            if track is not None and timestamp - track.raw.frame.timestamp >= HOLD_S:
                del self.tracks[side]
                track = None
            hand = hands.get(side)
            if hand is None or timestamp - hand.frame.timestamp >= HOLD_S:
                continue
            if track is None:
                self.tracks[side] = _Track(hand, hand)
            elif hand.frame.timestamp > track.raw.frame.timestamp:
                self._update_track(track, hand)
        return {side: track.pose for side, track in self.tracks.items()}

    def _update_track(self, track, hand):
        previous = track.raw
        if _board_pose(previous) and not _board_pose(hand):
            return  # A camera-relative pose can't replace a short gap in calibrated position.
        shared_board = _board_pose(previous) and _board_pose(hand)
        if not shared_board and (hand.slot != previous.slot or hand.anchored != previous.anchored
                                 or hand.frame.calibrated != previous.frame.calibrated):
            track.raw = track.pose = hand
            track.candidate = None
            return

        dt = hand.frame.timestamp - previous.frame.timestamp
        center, last_center = _palm(hand.points), _palm(previous.points)
        distance = np.linalg.norm(center - last_center)
        candidate = track.candidate
        interval = hand.frame.timestamp - candidate.frame.timestamp if candidate is not None else dt
        if interval <= 0.:
            return
        if hand.anchored and distance > .027 + .85 * interval:
            # A real relocation is accepted when a second, distinct sample agrees.
            if candidate is None or np.linalg.norm(center - _palm(candidate.points)) > .025 + .65 * interval:
                track.candidate = hand
                return

        filtered_center = _palm(track.pose.points)
        center_alpha = _blend(dt, distance / dt, 1.5, 8.)
        position = filtered_center + center_alpha * (center - filtered_center)

        relative = hand.points - center
        last_relative = previous.points - last_center
        filtered_relative = track.pose.points - filtered_center
        speed = np.median(np.linalg.norm(relative - last_relative, axis=1)) / dt
        shape_alpha = _blend(dt, speed, 1.7, 4.)
        delta = relative - filtered_relative
        # Protect fingers filled by the single-view fallback from large changes while
        # allowing consistently measured joints to respond to a quick articulation.
        measured = hand.targets[:, 3] > 0 if hand.targets is not None else np.zeros(len(delta), bool)
        limit = (.015 + .50 * dt) / np.maximum(np.linalg.norm(delta, axis=1), 1e-8)
        shape_weight = np.where(measured, shape_alpha, .70 * shape_alpha * np.minimum(limit, 1.))
        points = position + filtered_relative + shape_weight[:, None] * delta
        track.raw, track.pose = hand, replace(hand, points=points)
        track.candidate = None
