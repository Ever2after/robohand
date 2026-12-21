"""MediaPipe streaming landmarks with optional calibrated RGB-D anchoring."""

from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np

from .multiview import PALM

HAND_BONES = tuple(
    (a, b)
    for chain in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
                  (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0))
    for a, b in zip(chain, chain[1:])
)
# Left blue, right green, fused 3D joints amber: deep enough for the light previews and 3D
# views as well as for camera images.
HAND_BGR = {'left': (219, 111, 47), 'right': (74, 163, 22)}
PROJECTED_BGR = (11, 158, 245)
IDENTITY_GAP_MS = 320
# Every hand display (camera overlays, hand and robot previews, the 3D workspace) keeps its
# last pose this long after the frame it came from when tracking misses, then goes.
DISPLAY_HOLD_S = 1.


@dataclass
class PalmSample:
    timestamp_ms: int
    points: np.ndarray
    velocity: np.ndarray


def match_palms(detections, references, diagonal):
    """Associate at most two detections with distinct predicted palm positions."""
    if not detections or not references:
        return {}
    costs = []
    for label, pixels in detections:
        row = {None: 1.}
        for side, (prediction, tolerance) in references.items():
            error = np.mean(np.linalg.norm(pixels[PALM] - prediction, axis=1)) / diagonal
            # The handedness classifier breaks close ties. A clear geometric
            # match wins over a label that may have flipped with the hand's angle.
            cost = error + (.010 if side != label else 0.)
            if cost < tolerance:
                row[side] = cost / tolerance
        costs.append(row)

    best, best_cost = (), float('inf')
    for assignment in product(*costs):
        used = [side for side in assignment if side is not None]
        if len(used) != len(set(used)):
            continue
        cost = sum(row[side] for row, side in zip(costs, assignment))
        if cost < best_cost:
            best, best_cost = assignment, cost
    return {index: side for index, side in enumerate(best) if side is not None}


class HandIdentity:
    """Keep anatomical side labels on moving palms through short classifier errors."""

    def __init__(self):
        self.palms = {}
        self.unmatched = None

    def update(self, candidates, timestamp_ms, image_shape):
        self.palms = {side: sample for side, sample in self.palms.items()
                      if 0 <= timestamp_ms - sample.timestamp_ms <= IDENTITY_GAP_MS}
        diagonal = np.linalg.norm(image_shape[:2])
        if len(self.palms) == len(candidates) == 2:
            separation = np.mean(np.linalg.norm(candidates[0][2][PALM] - candidates[1][2][PALM], axis=1))
            if separation < .012 * diagonal:
                # Two indistinguishable detections give this view no basis for
                # swapping established tracks. Other views or the pose hold apply.
                self.unmatched = None
                return {}
        references = {}
        for side, sample in self.palms.items():
            elapsed = (timestamp_ms - sample.timestamp_ms) / 1000.
            references[side] = (sample.points + sample.velocity * min(elapsed, .12), .055 + .24 * elapsed)
        assignments = match_palms([(side, pixels) for _, side, pixels, _ in candidates], references, diagonal)
        used = set(assignments.values())
        hands = {}
        pending = None
        for index, (_, label, pixels, points) in enumerate(candidates):
            side = assignments.get(index, label)
            if index not in assignments and (side in used or side in hands):
                continue
            palm = pixels[PALM]
            if len(self.palms) == len(candidates) == 1 and not assignments and side not in self.palms:
                # A distant opposite label can be a genuinely new hand. Wait for
                # three consecutive samples while the existing pose hold bridges the gap.
                count = 1
                if self.unmatched is not None:
                    previous_label, previous_palm, stamp, previous_count = self.unmatched
                    if (previous_label == side and 0 < timestamp_ms - stamp <= IDENTITY_GAP_MS
                            and np.linalg.norm(palm.mean(axis=0) - previous_palm) < .10 * diagonal):
                        count += previous_count
                if count < 3:
                    pending = side, palm.mean(axis=0), timestamp_ms, count
                    continue
            velocity = np.zeros(2)
            previous = self.palms.get(side)
            if index in assignments and previous is not None and timestamp_ms > previous.timestamp_ms:
                elapsed = (timestamp_ms - previous.timestamp_ms) / 1000.
                measured = (palm - previous.points).mean(axis=0) / elapsed
                speed = np.linalg.norm(measured)
                velocity = .4 * previous.velocity + .6 * measured * min(1., diagonal / max(speed, 1e-9))
            self.palms[side] = PalmSample(timestamp_ms, palm, velocity)
            hands[side] = pixels, points
        self.unmatched = pending
        return hands


class HandTracker:
    def __init__(self, checkpoint, side, max_width):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.side = side
        self.last_side = None
        self.max_width = max_width
        self.identity = HandIdentity()
        self.model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(checkpoint)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
        ))

    def predict(self, rgb, timestamp_ms, *, side=None, fallback=False):
        preferred_side = self.side if side is None else side
        candidates = [hand for hand in self.detect(rgb, timestamp_ms)
                      if preferred_side in ('auto', hand[1]) or fallback]
        if candidates:
            _, side, pixels, points = max(candidates, key=lambda hand: (preferred_side in ('auto', hand[1]),
                                                                       hand[1] == self.last_side, hand[0]))
            self.last_side = side
            return pixels, points, side
        self.last_side = None
        return None

    def predict_all(self, rgb, timestamp_ms):
        candidates = sorted(self.detect(rgb, timestamp_ms), key=lambda hand: -hand[0])
        return self.identity.update(candidates, timestamp_ms, rgb.shape)

    def detect(self, rgb, timestamp_ms):
        scale = min(1., self.max_width / rgb.shape[1])
        image = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        result = self.model.detect_for_video(self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(image),
        ), timestamp_ms)
        candidates = []
        for classification, image_points, world_points in zip(result.handedness, result.hand_landmarks,
                                                               result.hand_world_landmarks):
            category = classification[0]
            side = category.category_name.lower()
            if side in ('left', 'right'):
                pixels = np.array([(p.x * rgb.shape[1], p.y * rgb.shape[0]) for p in image_points])
                points = np.array([(p.x, p.y, p.z) for p in world_points])
                if np.isfinite(points).all() and np.isfinite(pixels).all():
                    candidates.append((category.score, side, pixels, points))
        return candidates

    def close(self):
        self.model.close()


def draw_hand_landmarks(image, pixels, *, projected=False, side=None, line_width=2):
    """Draw the MediaPipe joint layout, skipping non-visible points and their edges."""
    output = image.copy()
    height, width = output.shape[:2]
    valid = np.isfinite(pixels).all(axis=1) & ((pixels >= 0) & (pixels < [width, height])).all(axis=1)
    points = np.rint(np.where(valid[:, None], pixels, 0)).astype(np.int32)
    color = PROJECTED_BGR if projected else HAND_BGR.get(side, HAND_BGR['right'])
    for a, b in HAND_BONES:
        if valid[a] and valid[b]:
            cv2.line(output, tuple(points[a]), tuple(points[b]), color, line_width, cv2.LINE_AA)
    for point in points[valid]:
        cv2.circle(output, tuple(point), line_width + 1, color, -1, cv2.LINE_AA)
    if side is not None and valid[0]:
        cv2.putText(output, side[0].upper(), tuple(points[0] + [5, -6]),
                    cv2.FONT_HERSHEY_SIMPLEX, .47, color, 1, cv2.LINE_AA)
    return output


def hand_extent(pixels):
    """Centre and diagonal of the joints that have a position, or None."""
    found = pixels[np.isfinite(pixels).all(axis=1)]
    if not len(found):
        return None
    low, high = found.min(axis=0), found.max(axis=0)
    return (low + high) * .5, float(np.linalg.norm(high - low))


def rescaled(pixels, source, target):
    """Pixels of an image ``source`` (w, h) wide in one ``target`` wide."""
    return pixels if tuple(source) == tuple(target) else pixels * np.divide(target, source)


class LandmarkHold:
    """Each camera's last hands, kept ``seconds`` after the tracker loses them so a missed
    detection does not blink the overlay off. A newer hand on top of a held one of the other
    side takes its place: the classifier flipped the label, there is no second hand."""

    def __init__(self, seconds=DISPLAY_HOLD_S):
        self.seconds = seconds
        self.views = {}

    def clear(self):
        self.views.clear()

    def add(self, slot, timestamp, hands, size, *, projected=False):
        """Record ``hands`` ({side: pixels}) seen at ``timestamp`` in an image ``size`` (w, h)."""
        held = self.views.setdefault(slot, {})
        for side, pixels in hands.items():
            if side in held and held[side][0] >= timestamp:
                continue
            held[side] = timestamp, pixels, tuple(size), projected
            if (extent := hand_extent(pixels)) is None:
                continue
            for other in [other for other, entry in held.items() if other != side and entry[0] < timestamp]:
                _, old, old_size, _ = held[other]
                old_extent = hand_extent(rescaled(old, old_size, size))
                if (old_extent is not None and np.linalg.norm(old_extent[0] - extent[0])
                        < .5 * max(old_extent[1], extent[1])):
                    del held[other]

    def recent(self, slot, now, size):
        """{side: (pixels, projected)} seen in ``slot`` within ``seconds``, in an image ``size`` wide."""
        held = self.views.get(slot, {})
        for side in [side for side, entry in held.items() if now - entry[0] > self.seconds]:
            del held[side]
        return {side: (rescaled(pixels, source, size), projected)
                for side, (_, pixels, source, projected) in held.items()}


def anchor_pose(pixels, points, depth, camera):
    """Estimate a metric wrist translation with palm-depth samples and keep stable finger geometry."""
    local = points - points[0]
    if depth is None or camera is None:
        return local, False
    offsets = []
    height, width = depth.shape
    # Use palm points where fingers and tabletop are less likely to contaminate depth.
    for index in (0, 5, 9, 13, 17):
        x, y = np.rint(pixels[index]).astype(int)
        if not (0 <= x < width and 0 <= y < height):
            continue
        patch = depth[max(0, y-2):y+3, max(0, x-2):x+3]
        valid = patch[np.isfinite(patch) & (patch > .05) & (patch < 2.)]
        if valid.size >= 5 and np.ptp(np.quantile(valid, [.2, .8])) < .04:
            offsets.append(float(np.median(valid)) - local[index, 2])
    if len(offsets) < 2 or np.median(np.abs(offsets - np.median(offsets))) > .035:
        return local, False
    z = np.median(offsets)
    wrist_world = camera.unproject(pixels[:1], [z])[0]
    return local @ camera.world_from_camera[:3, :3].T + wrist_world, True
