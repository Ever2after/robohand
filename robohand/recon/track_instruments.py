"""Track instruments through a whole take by alternating SAM 3.1 mask tracking and multi-view silhouette fits.

Text prompts do not identify these instruments reliably, so tracking starts from one known pose per
instrument (taken from an existing trajectory at ``--anchor-time``) and propagates forward and backward:

1. The last accepted pose is projected into every camera; its visible silhouette (hand pixels removed)
   prompts SAM 3.1 to track the instrument through the next batch of frames in that camera. Each batch
   tracks a native-resolution crop of its own (``batch_crop``) around where the instrument can be during the
   batch: at its pose, carried by the hand that holds it, or taken by a hand that comes near it.
2. Each frame of the batch is fitted to the tracked masks with ``tool_silhouettes.fit_pose``, seeded both
   with the batch-start pose and, when a hand holds the instrument, with that pose carried by the hand.
   Hand pixels come from the projected MANO meshes and count as occluders.
3. The last accepted fit prompts the next batch. The fit keeps the cameras consistent and re-prompts a
   camera whose 2D track was lost or switched to another object. An instrument at rest stays at rest until
   two accepted fits in a row leave its resting place; a held instrument goes along with its hand through a
   batch that fits nothing. A cropped batch that fits fewer than half of its frames is redone on the whole
   camera regions.

Fits far off their neighbours' path are dropped (``drop_spikes``) and the rest get the temporal passes of
``fit_tool_motion``. Three steps:

    python -m robohand.recon.track_instruments layout <session> <hands npz> <template layout> <work dir>
    python -m robohand.recon.track_instruments track <session> <hands npz> <work dir> <anchor tracks> \\
        --tool forceps --anchor-time 24
    python -m robohand.recon.track_instruments merge <work dir> <anchor tracks> --hands <hands npz> --out tracks.json
"""
from __future__ import annotations

import argparse
import logging
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import json
from multiprocessing import get_context
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import fit_tool_motion
from .fit_tool_motion import neighbour_prediction, supporting_views, temporal_passes, view_evidence
from .session import Session
from .tool_motion_frames import extract
from .tool_motion_masks import mask_prompt
from .tool_silhouettes import MaskView, Pose, cost, fit_pose, instrument_geometry, interpolate, pose_at

LENGTHS = {"needle_holder": .178, "forceps": .18}
HOLD_DISTANCE = .02            # m between the hand mesh and the instrument while it is held
MODEL = None


# ---------------------------------------------------------------- layout and frames
def make_layout(session, hands, template, step):
    """The template's camera regions on the hand track's timeline, every ``step``-th frame, kept at native
    resolution: each tracking batch crops its own region from them (``batch_crop``)."""
    times = hands["times"]
    offsets = {str(n): float(o) for n, o in zip(hands["cameras"], hands["offsets"])}
    indices = list(range(0, len(times), step))
    cameras = {}
    for name, crop in template["cameras"].items():
        camera = session.cameras[name]
        camera.offset = offsets.get(name, 0.)
        frames = camera.frames[camera.frames_at(times[indices])]
        x0, y0, x1, y1 = crop["native_roi"]
        native = {"origin": [x0, y0], "scale": [1., 1.], "native_roi": [x0, y0, x1, y1], "image_size": [x1 - x0, y1 - y0]}
        if "webcam_roi" in crop:
            native["webcam_roi"] = crop["webcam_roi"]
        cameras[name] = {**native, "frames": {str(i): int(f) for i, f in zip(indices, frames)}}
    return {"times": times.tolist(), "sampled_indices": indices, "camera_offsets": offsets, "cameras": cameras,
            "reference_cameras": template.get("reference_cameras", [])}


SAM_SIDE = 1008                # SAM 3.1 input side: larger crops are downscaled to it
CROP_MARGIN_M = .04            # around the instrument and the hands that may move it during a batch
NEAR_HAND_M = .10              # a hand this close to a free instrument may pick it up within the batch


def crop_points(model, hands, pose, side, at, indices):
    """Board-frame points a batch's crops must contain: the instrument at ``pose``; if hand ``side`` holds it,
    the instrument carried by that hand and the hand itself on every frame; else any hand that comes within
    NEAR_HAND_M of it."""
    tool = model.world_vertices(pose)
    points = [tool]
    near = cKDTree(tool)
    for index in indices:
        for hand in range(2):
            vertices = hands.vertices[index, hand]
            if not np.isfinite(vertices).all():
                continue
            if hand == side:
                carried = hands.carry(pose, side, at, index)
                if carried is not None:
                    points.append(model.world_vertices(carried))
                points.append(vertices)
            elif near.query(vertices)[0].min() < NEAR_HAND_M:
                points.append(vertices)
    return np.concatenate(points)


def batch_crop(camera, roi, points, whole=False):
    """Square crop of native pixels around the projected ``points`` plus CROP_MARGIN_M, inside ``roi``
    (x0, y0, x1, y1), downscaled to SAM_SIDE when larger; the whole ``roi`` when ``whole`` or when no point
    lies in front of the camera. Adds ``px_per_cm`` at the points' depth and the ``padding_px`` MaskView keeps
    around a mask."""
    x0, y0, x1, y1 = roi
    depth = camera.to_camera(points)[:, 2]
    front = depth > .05
    whole = whole or not front.any()
    px_per_m = camera.focal / float(np.median(depth[front]) if front.any() else max(camera.t[2], .1))   # else the board's depth
    if whole:
        low, high = np.array([x0, y0], float), np.array([x1, y1], float)
    else:
        uv = np.clip(camera.project(points[front]), [x0, y0], [x1, y1])
        low, high = uv.min(axis=0) - CROP_MARGIN_M * px_per_m, uv.max(axis=0) + CROP_MARGIN_M * px_per_m
    side = int(np.ceil(max(high - low)))
    size = np.minimum(side, [x1 - x0, y1 - y0]) if not whole else np.array([x1 - x0, y1 - y0])
    corner = np.clip(np.rint((low + high) / 2 - size / 2), [x0, y0], [x1, y1] - size).astype(int)
    scale = min(1., SAM_SIDE / max(size))
    image_size = np.maximum(1, np.rint(size * scale)).astype(int)
    effective = image_size / size
    px_per_cm = px_per_m * float(effective.mean()) / 100
    return {"origin": corner.tolist(), "scale": effective.tolist(), "image_size": image_size.tolist(),
            "native_size": size.tolist(), "px_per_cm": px_per_cm, "padding_px": int(round(6.5 * px_per_cm))}


def crop_frames(folder, roi, crop, indices):
    """The ``crop`` of each sampled frame stored in ``folder`` (native frames of the camera's ``roi``)."""
    (x, y), (w, h) = np.subtract(crop["origin"], roi[:2]), crop["native_size"]
    images = []
    for index in indices:
        image = cv2.imread(str(folder / f"{index:04}.jpg"))
        if image is None:
            raise OSError(f"Missing frame {index} in {folder}")
        patch = image[y:y + h, x:x + w]
        if tuple(crop["image_size"]) != (w, h):
            patch = cv2.resize(patch, tuple(crop["image_size"]), interpolation=cv2.INTER_AREA)
        images.append(patch)
    return images


# ---------------------------------------------------------------- hands
class Hands:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as file:
            self.times = file["times"]
            self.vertices = file["mano_vertices"].astype(float)
            self.faces = file["mano_faces"]
            self.palms = file["palm_rotation"].astype(float)
        self.masks = {}

    def center(self, index, side):
        v = self.vertices[index, side]
        return v.mean(axis=0) if np.isfinite(v).all() else None

    def mask(self, camera, crop, index, shape):
        key = (camera.name, index, tuple(crop["origin"]), tuple(crop["scale"]), shape)
        if key not in self.masks:
            self.masks[key] = self._mask(camera, crop, index, shape)
        return self.masks[key]

    def _mask(self, camera, crop, index, shape):
        out = np.zeros(shape, np.uint8)
        origin, scale = np.asarray(crop["origin"]), np.asarray(crop["scale"])
        for side in range(2):
            v = self.vertices[index, side]
            if not np.isfinite(v).all():
                continue
            pixels = np.rint((camera.project(v) - origin) * scale * 16).astype(np.int32)
            for triangle in pixels[self.faces[side]]:
                cv2.fillConvexPoly(out, triangle, 1, shift=4)
        return out.astype(bool)

    def holder(self, model, pose, index):
        """The hand whose mesh comes within HOLD_DISTANCE of the instrument at ``index``, or None."""
        tool = model.world_vertices(pose)
        distances = [cKDTree(v).query(tool)[0].min() if np.isfinite(v := self.vertices[index, side]).all() else np.inf
                     for side in range(2)]
        side = int(np.argmin(distances))
        return side if distances[side] < HOLD_DISTANCE else None

    def carry(self, pose, side, start, index):
        """``pose`` moved rigidly with hand ``side`` from frame ``start`` to frame ``index``."""
        a, b = self.center(start, side), self.center(index, side)
        if a is None or b is None or not (np.isfinite(self.palms[start, side]).all()
                                          and np.isfinite(self.palms[index, side]).all()):
            return None
        relative = Rotation.from_matrix(self.palms[index, side]) * Rotation.from_matrix(self.palms[start, side]).inv()
        return Pose(b + relative.apply(pose.position - a), relative * pose.rotation, pose.opening)


# ---------------------------------------------------------------- masks
SKIN = dict(red_blue=25, red_green=7)


def min_area(px_per_cm):
    """Smallest instrument mask worth using: 0.24 cm^2 (40 px at the 13 px/cm of the old fixed crops)."""
    return max(40, int(.24 * px_per_cm ** 2))


def clean_mask(mask, image, expected, px_per_cm):
    """Drop skin and silicone pixels and keep components that lie mostly within 0.8 cm of the expected silhouette."""
    blue, green, red = image.astype(np.int16).transpose(2, 0, 1)
    keep = mask & ~((red - blue > SKIN["red_blue"]) & (red - green > SKIN["red_green"]))
    reach = 2 * int(round(.8 * px_per_cm)) + 1
    near = cv2.dilate(expected.astype(np.uint8), np.ones((reach, reach), np.uint8)).astype(bool) \
        if expected.any() else np.ones_like(keep)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8))
    result = np.zeros_like(keep)
    for label in range(1, count):
        component = labels == label
        if stats[label, cv2.CC_STAT_AREA] >= .08 * px_per_cm ** 2 and (component & near).sum() >= .5 * component.sum():
            result |= component
    return result if result.sum() >= min_area(px_per_cm) else None


def track_batch(sam, images, prompt_mask, workdir, label, px_per_cm):
    """SAM 3.1 masks for a batch of crops of one camera (prompt on the first), {position in batch: mask}."""
    prompt = mask_prompt(prompt_mask, offset_px=max(11, round(.85 * px_per_cm)))
    if prompt is None:
        return {}
    chunk = Path(tempfile.mkdtemp(prefix=f"{label}-", dir=workdir))
    try:
        for ordinal, image in enumerate(images):
            if not cv2.imwrite(str(chunk / f"{ordinal:06}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not write a {label} crop to {chunk}")
        return {s: m for s, m in sam.track_points(chunk, {0: prompt}, len(images), threshold=.35)
                if 0 <= s < len(images)}
    finally:
        for frame in chunk.iterdir():
            frame.unlink()
        chunk.rmdir()


# ---------------------------------------------------------------- fitting workers
def initialize(name, length):
    global MODEL
    cv2.setNumThreads(1)
    MODEL = instrument_geometry(name, length)
    fit_tool_motion.MODEL = MODEL          # for fit_tool_motion.temporal_refit


STATIC_MARGIN = .15            # cost a moved fit must save before a resting instrument is moved


@dataclass
class FrameTask:
    index: int
    seeds: list
    views: list
    resting: Pose | None = None


def fit_frame(task):
    model = MODEL
    best = None
    for seed in task.seeds:
        pose, usable = fit_pose(model, task.views, seed)
        loss = cost(task.views, model, pose)
        if best is None or (usable, -loss) > (best[1], -best[2]):
            best = (pose, usable, loss)
    pose, usable, loss = best
    if task.resting is not None:
        # A hand passing over a resting instrument can drag its 2D track away; the instrument moves only
        # when its resting place no longer explains the masks.
        resting_loss = cost(task.views, model, task.resting)
        if resting_loss <= loss + STATIC_MARGIN:
            supported = supporting_views(view_evidence(task.views, model, task.resting))
            return task.index, task.resting, float(resting_loss), supported, bool(resting_loss <= 1.35)
    supported = supporting_views(view_evidence(task.views, model, pose))
    accepted = usable and loss <= 1.35 and len(supported) >= min(3, len(task.views))
    return task.index, pose, float(loss), supported, bool(accepted)


def same_place(a, b):
    """Within 5 mm and 3 degrees of each other."""
    return (np.linalg.norm(a.position - b.position) <= .005
            and np.degrees((a.rotation.inv() * b.rotation).magnitude()) <= 3.)


REST_FRAMES = 30               # an instrument is at rest once its accepted fits stay in one place for 1 s


def resting(history):
    """The last accepted pose if the accepted fits of the last REST_FRAMES frames or more (at least three) all
    stayed in its place, else None. ``history`` holds (frame index, pose) in tracking order. A short still run
    is not enough: a hand also holds an instrument still for a moment, and a wrong pose accepted as a still
    seed repeats itself exactly."""
    if len(history) < 3:
        return None
    last_index, last = history[-1]
    run, first = 0, last_index
    for index, pose in reversed(history):
        if not same_place(last, pose):
            break
        run, first = run + 1, index
    return last if run >= 3 and abs(last_index - first) >= REST_FRAMES else None


# ---------------------------------------------------------------- propagation
SUPPORT_HAND_M = .04           # an instrument this close to a hand mesh may be held by it ...
SUPPORT_TABLE_M = .04          # ... else it must lie on the table: lowest point this close to the board plane
WORK_VOLUME = np.array([[-.25, .55], [-.45, .25], [-.03, .45]])   # m, board frame (x, y, z): where instruments go


def in_work_volume(vertices):
    return not ((vertices < WORK_VOLUME[:, 0]) | (vertices > WORK_VOLUME[:, 1])).any()


def supported(model, hands, pose, index):
    """Whether ``pose`` is physically possible at frame ``index``: inside WORK_VOLUME, and held (a hand mesh
    within SUPPORT_HAND_M) or lying on the table (lowest point within SUPPORT_TABLE_M of the board plane).
    An instrument does not float: a fit in mid-air with no hand near it matched something else."""
    vertices = model.world_vertices(pose)
    if not in_work_volume(vertices):
        return False
    if vertices[:, 2].min() < SUPPORT_TABLE_M:
        return True
    return any(np.isfinite(hand := hands.vertices[index, side]).all()
               and cKDTree(hand).query(vertices)[0].min() < SUPPORT_HAND_M for side in range(2))


def propagate(sam, pool, session, layout, frames_dir, hands, model, start_pose, order, batch, workdir, log):
    """Track along ``order`` (sampled frame indices, first one at ``start_pose``). Returns {index: (pose, views, loss)}.

    An instrument at rest stays at rest across batches, however few frames a batch fits while a hand covers
    it: it is released only by two accepted fits in a row away from its resting place. A held instrument
    goes along with its hand through batches that fit nothing. A fit that floats in mid-air with no hand near it
    is not accepted (``supported``). A cropped batch that
    fits fewer than half of its frames is tracked again on the whole camera regions, and after a batch that
    stays short of half the next one starts on the whole regions."""
    results = {}
    pose, at = start_pose, order[0]
    rest = start_pose if hands.holder(model, start_pose, at) is None else None
    history = []                                          # (index, pose) of every accepted fit, in order
    lost = False
    names = list(layout["cameras"])

    def attempt(indices, fit_first, side, still, whole):
        # One crop per camera for the whole batch, around where the instrument can be during it.
        points = crop_points(model, hands, pose, side, at, indices)
        crops = {name: batch_crop(session.cameras[name], layout["cameras"][name]["native_roi"], points, whole)
                 for name in names}
        with ThreadPoolExecutor(max_workers=len(names)) as io:
            images = dict(zip(names, io.map(lambda name: crop_frames(
                frames_dir / name, layout["cameras"][name]["native_roi"], crops[name], indices), names)))
        hands.masks.clear()
        tracked = {}
        vertices = model.world_vertices(pose)
        for name in names:
            camera, crop = session.cameras[name], crops[name]
            shape = tuple(crop["image_size"][::-1])
            expected = model.silhouette(camera, vertices, np.asarray(crop["origin"]), np.asarray(crop["scale"]), shape)
            visible = expected & ~hands.mask(camera, crop, at, shape)
            if visible.sum() >= min_area(crop["px_per_cm"]):
                found = track_batch(sam, images[name], visible, workdir, name, crop["px_per_cm"])
                tracked[name] = {indices[s]: mask for s, mask in found.items()}
        tasks = []
        for index in indices if fit_first else indices[1:]:
            carried = hands.carry(pose, side, at, index) if side is not None else None
            seeds = [pose] + ([carried] if carried else [])
            views = []
            for name, masks in tracked.items():
                mask = masks.get(index)
                if mask is None or not mask.any():
                    continue
                camera, crop = session.cameras[name], crops[name]
                shape = tuple(crop["image_size"][::-1])
                # Keep mask pieces near the instrument where it is and where its hand would take it.
                expected = np.zeros(shape, bool)
                for seed in seeds:
                    expected |= model.silhouette(camera, model.world_vertices(seed), np.asarray(crop["origin"]),
                                                 np.asarray(crop["scale"]), shape)
                clean = clean_mask(mask, images[name][indices.index(index)], expected, crop["px_per_cm"])
                if clean is not None:
                    views.append(MaskView(camera, crop, clean, hands.mask(camera, crop, index, shape)))
            if len(views) >= 2:
                tasks.append(FrameTask(index, seeds, views, still))
        views_of = {task.index: task.views for task in tasks}
        accepted, floating = {}, 0
        for index, fitted, loss, _, ok in pool.map(fit_frame, tasks):
            if ok and supported(model, hands, fitted, index):
                accepted[index] = (fitted, views_of[index], loss)
            elif ok:
                floating += 1
        return {"crops": crops, "cameras": len(tracked), "fitted": len(tasks), "accepted": accepted,
                "floating": floating, "whole": whole, "short": 2 * len(accepted) < len(tasks) or not tasks}

    for begin in range(0, len(order) - 1, batch):
        indices = order[begin:begin + batch + 1]          # indices[0] == at: the prompted frame
        side = hands.holder(model, pose, at)
        still = rest or (pose if side is None else None)
        # The first batch fits its prompted frame too: an anchor frame is otherwise fitted only by the pass
        # arriving from the neighbouring anchor.
        run = attempt(indices, begin == 0, side, still, whole=lost)
        retried = False
        if run["short"] and not run["whole"]:
            retried = True
            wide = attempt(indices, begin == 0, side, still, whole=True)
            if len(wide["accepted"]) > len(run["accepted"]):
                run = wide
        accepted = sorted(run["accepted"], key=indices.index)
        results.update(run["accepted"])
        history += [(i, results[i][0]) for i in accepted]
        lost = run["short"]
        if rest is not None and len(history) >= 2 and not any(same_place(rest, p) for _, p in history[-2:]):
            rest = None
        rest = rest or resting(history)
        # The next batch is prompted at its first frame, indices[-1]: at the resting place, or at the last fit
        # carried there by its hand. With no accepted fit an instrument that a hand held at the start of the
        # batch goes along with that hand (left where it was last seen, the prompt soon misses it: on the
        # needle-holder handover the backward pass then fitted 18 of 170 frames instead of 136); an instrument
        # no hand held stays where it was.
        if rest is not None:
            pose = rest
        elif accepted:
            pose, at = results[accepted[-1]][0], accepted[-1]
            side_now = hands.holder(model, pose, at)
            if at != indices[-1] and side_now is not None:
                pose = hands.carry(pose, side_now, at, indices[-1]) or pose
        elif side is not None:
            pose = hands.carry(pose, side, at, indices[-1]) or pose
        at = indices[-1]
        density = {name: round(crop["px_per_cm"], 1) for name, crop in run["crops"].items()}
        log.append({"frames": [indices[0], indices[-1]], "cameras": run["cameras"], "fitted": run["fitted"],
                    "accepted": len(accepted), "floating": run["floating"], "held_by": side, "resting": rest is not None,
                    "whole_regions": run["whole"], "retried": retried, "px_per_cm": density})
        print(f"  {indices[0]:4d}-{indices[-1]:4d}: {run['cameras']} cameras, {len(accepted)}/{run['fitted']} accepted, "
              f"{str(run['floating']) + ' floating, ' if run['floating'] else ''}hand {side}{', resting' if rest is not None else ''}"
              f"{', whole regions' if run['whole'] else ''}{' (retried)' if retried else ''}, "
              f"{min(density.values()):.0f}-{max(density.values()):.0f} px/cm", flush=True)
    return results


SPIKE_MM = 80.                 # departure of either end from the neighbours' interpolation that marks a wrong fit


def drop_spikes(estimates, times, length):
    """Remove fits whose ends (origin and the point ``length`` along the axis) leave the path of their fitted
    neighbours by more than SPIKE_MM: a mask on the wrong object in a frame or two. A turn about the
    instrument's own axis moves neither end. Worst first, so a spike does not condemn the neighbours it pulls
    along. Returns the removed indices."""
    def ends(pose):
        return np.stack((pose.position, pose.position + length * pose.rotation.as_matrix()[:, 0]))

    removed = []
    while True:
        worst, score = None, SPIKE_MM
        for index in estimates:
            prior = neighbour_prediction(estimates, times, index)
            if prior is None:
                continue
            moved = 1000 * np.linalg.norm(ends(estimates[index]) - ends(prior), axis=1).max()
            if moved > score:
                worst, score = index, moved
        if worst is None:
            return removed
        del estimates[worst]
        removed.append(worst)


HELD_GAP = 60                  # frames (2 s at 30 fps) a held instrument may be carried through untracked


def grip(hands, pose, side, index):
    """``pose`` in the palm frame of hand ``side`` at ``index``."""
    rotation = Rotation.from_matrix(hands.palms[index, side])
    return Pose(rotation.inv().apply(pose.position - hands.center(index, side)), rotation.inv() * pose.rotation,
                pose.opening)


def ungrip(hands, held, side, index):
    rotation = Rotation.from_matrix(hands.palms[index, side])
    return Pose(hands.center(index, side) + rotation.apply(held.position), rotation * held.rotation, held.opening)


def finalize(estimates, hands, model, offset, max_gap, step, frames):
    """Replay anchors from the fitted frames.

    * A gap longer than ``max_gap`` that ends where it started (``same_place``) is a resting instrument
      covered by a hand: a ``static_park`` anchor holds it there.
    * A gap longer than ``max_gap`` with the same hand holding the instrument on both sides (at most HELD_GAP)
      is filled every ``step`` frames by carrying the interpolated grip with that hand (``hand_carried``).
    * Where tracking stops while no hand touches the instrument, it was put down: a ``static_park`` anchor keeps
      it at its last fitted pose until it is fitted again.
    """
    fitted = sorted(estimates)
    rows = []
    if fitted and fitted[0] > 0 and hands.holder(model, estimates[fitted[0]], fitted[0]) is None:
        rows.append(estimates[fitted[0]].anchor(0, "static_park", offset))
    for k, index in enumerate(fitted):
        pose = estimates[index]
        rows.append(pose.anchor(index, "silhouette", offset))
        following = fitted[k + 1] if k + 1 < len(fitted) else frames
        if following - index <= max_gap:
            continue
        if following < frames and same_place(pose, estimates[following]):
            rows.append(pose.anchor(index + 1, "static_park", offset))
            continue
        if following < frames and following - index <= HELD_GAP:
            side = hands.holder(model, pose, index)
            if side is not None and side == hands.holder(model, estimates[following], following):
                first, last = grip(hands, pose, side, index), grip(hands, estimates[following], side, following)
                for frame in range(index + step, following, step):
                    if hands.center(frame, side) is None or not np.isfinite(hands.palms[frame, side]).all():
                        continue
                    held = interpolate(first, last, (frame - index) / (following - index))
                    rows.append(ungrip(hands, held, side, frame).anchor(frame, "hand_carried", offset))
                continue
        if index + 1 < frames and hands.holder(model, pose, index + 1) is None:
            rows.append(pose.anchor(index + 1, "static_park", offset))
    return rows


FLAT_NORMAL = {"needle_holder": (0., 0., 1.), "forceps": (0., 1., 0.), "scalpel_handle": (0., 0., 1.), "retractor": (0., 0., 1.), "scissors": (0., 0., 1.)}


def reference_points(name, model, length):
    """Model-frame points that annotations name: (back, tip) at zero opening."""
    model.world_vertices(Pose(np.zeros(3), Rotation.identity(), 0.))
    site = {model.model.site(i).name: model.data.site_xpos[i].copy() for i in range(model.model.nsite)}
    if name in ("needle_holder", "scissors"):
        return (site["ring_a"] + site["ring_b"]) / 2, (site["tip_a"] + site["tip_b"]) / 2
    if name == "forceps":
        return np.zeros(3), (site["tip_a"] + site["tip_b"]) / 2
    return np.zeros(3), np.array([length, 0., 0.])


def camera_ray(camera, uv):
    direction = camera.R.T @ np.r_[camera.normalize(np.asarray(uv, float)[None])[0], 1.]
    return camera.center, direction / np.linalg.norm(direction)


def least_squares_point(rays, planes):
    rows, values = [], []
    for center, direction in rays:
        projector = np.eye(3) - np.outer(direction, direction)
        rows.append(projector)
        values.append(projector @ center)
    for center, normal in planes:
        rows.append(normal[None])
        values.append([normal @ center])
    return np.linalg.lstsq(np.vstack(rows), np.concatenate(values), rcond=None)[0]


def pose_from_marks(session, name, model, length, marks):
    """Initial pose from native-pixel marks per camera: ``tip``/``back`` points and optional ``axis`` points
    along the instrument. An end seen in one camera is placed on the axis plane of another. The instrument is
    rolled to lie flat; the silhouette fit corrects the roll."""
    rays = {"tip": [], "back": []}
    planes = {"tip": [], "back": []}
    for camera_name, mark in marks.items():
        camera = session.cameras[camera_name]
        line = [mark[k] for k in ("back", "tip") if k in mark] + mark.get("axis", [])
        normal = None
        if len(line) >= 2:
            center, a = camera_ray(camera, line[0])
            _, b = camera_ray(camera, line[1])
            normal = np.cross(a, b) / np.linalg.norm(np.cross(a, b))
        for end in ("tip", "back"):
            if end in mark:
                rays[end].append(camera_ray(camera, mark[end]))
            elif normal is not None:
                planes[end].append((camera.center, normal))
    if any(len(rays[e]) + len(planes[e]) < 2 or not rays[e] for e in rays):
        raise ValueError(f"{name}: each end needs a ray and a second ray or axis line")
    back, tip = (least_squares_point(rays[e], planes[e]) for e in ("back", "tip"))
    local_back, local_tip = reference_points(name, model, length)

    def frame(axis, normal):
        axis = axis / np.linalg.norm(axis)
        second = normal - (normal @ axis) * axis
        second /= np.linalg.norm(second)
        return np.column_stack((axis, second, np.cross(axis, second)))

    rotation = frame(tip - back, np.array([0., 0., 1.])) @ frame(local_tip - local_back, np.asarray(FLAT_NORMAL[name])).T
    return Pose(back - rotation @ local_back, Rotation.from_matrix(rotation), 0.)


def anchor_pose(tracks, name, time_s):
    first, last = tracks["time_s"]
    index = int(round((time_s - first) / (last - first) * (tracks["frames"] - 1)))
    track = tracks["tools"][name]
    return pose_at(track["anchors"], index, max(track["max_gap_frames"], 1))


def track_tool(args):
    session = Session(args.session)
    layout = json.loads((args.work / "layout.json").read_text())
    tracks = json.loads(args.anchors.read_text())
    hands = Hands(args.hands)
    times = np.asarray(layout["times"])
    if hands.times.shape != times.shape or not np.allclose(hands.times, times, atol=1e-6, rtol=0):
        raise ValueError("The hand track and the layout use different timelines")
    length = tracks["tools"][args.tool].get("length_m") or LENGTHS[args.tool]
    model = instrument_geometry(args.tool, length)
    anchors = []
    for anchor_time in args.anchor_time:
        pose = anchor_pose(tracks, args.tool, anchor_time)
        if pose is None:
            raise ValueError(f"No {args.tool} pose at {anchor_time} s in the anchor tracks")
        anchors.append((anchor_time, pose, True))
    for entry in json.loads(args.anchor_marks.read_text()) if args.anchor_marks else []:
        if args.tool in entry["tools"]:
            anchors.append((entry["time_s"], pose_from_marks(session, args.tool, model, length,
                                                             entry["tools"][args.tool]), False))
    samples = np.asarray(layout["sampled_indices"])
    if args.time_range:
        # Track only this part of the take: anchors outside it are not used and passes stop at its ends.
        start, end = args.time_range
        samples = samples[(times[samples] >= start) & (times[samples] <= end)]
        anchors = [a for a in anchors if start <= a[0] <= end]
    if not anchors:
        raise ValueError("Give --anchor-time or --anchor-marks for this instrument (inside --time-range)")
    anchors.sort(key=lambda a: a[0])
    positions = [int(np.argmin(np.abs(times[samples] - t))) for t, _, _ in anchors]
    os.environ.setdefault("TQDM_DISABLE", "1")
    from ..motion.segmentation import Sam31VideoSegmenter

    sam = Sam31VideoSegmenter(args.checkpoint, device=args.device, confidence=.35)
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("sam3"):
            logging.getLogger(name).setLevel(logging.WARNING)
    log = []
    frames_dir = args.work / "frames"
    (args.work / "tmp").mkdir(exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix=f"track-{args.tool}-", dir=args.work / "tmp"))
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=initialize, initargs=(args.tool, length)) as pool:
        results = {}
        # Each anchor propagates to its neighbouring anchors; frames reached from two sides keep the better fit.
        for j, ((anchor_time, start, _), k) in enumerate(zip(anchors, positions)):
            low = positions[j - 1] if j else 0
            high = positions[j + 1] if j + 1 < len(anchors) else len(samples) - 1
            for label, order in (("forward", samples[k:high + 1]), ("backward", samples[low:k + 1][::-1])):
                if len(order) < 2:
                    continue
                print(f"{args.tool} {label} from {times[order[0]]:.2f} s to {times[order[-1]]:.2f} s", flush=True)
                found = propagate(sam, pool, session, layout, frames_dir, hands, model, start,
                                  [int(i) for i in order], args.batch, workdir, log)
                for index, value in found.items():
                    if index not in results or value[2] < results[index][2]:
                        results[index] = value
        estimates = {i: pose for i, (pose, _, _) in results.items()}
        spikes = drop_spikes(estimates, times, length)
        if spikes:
            print(f"{args.tool}: dropped {len(spikes)} fits off the neighbours' path at "
                  f"{', '.join(f'{times[i]:.2f}' for i in sorted(spikes))} s", flush=True)
        for (_, start, exact), k in zip(anchors, positions):
            if not exact and int(samples[k]) not in estimates:
                print(f"{args.tool}: the marked pose at {times[samples[k]]:.2f} s was not refitted", flush=True)
        if args.temporal_sweeps:
            views = [FrameTask(i, [], v) for i, (_, v, _) in results.items()]
            temporal_passes(pool, estimates, views, times, args.temporal_sweeps, .1, .05)
        for (anchor_time, start, exact), k in zip(anchors, positions):
            if exact:
                estimates.setdefault(int(samples[k]), start)
    workdir.rmdir()
    reference = tracks["tools"][args.tool]["anchors"][0]
    offset = float(np.linalg.norm(np.subtract(reference["tip_m"], reference["position_m"]))) if "tip_m" in reference \
        else length
    step = int(samples[1] - samples[0])
    rows = [estimates[i].anchor(i, "silhouette", offset) for i in sorted(estimates)]
    out = {"anchors": rows, "length_m": length, "tip_offset_m": offset, "max_gap_frames": 4 * step,
           "anchor_times_s": [a[0] for a in anchors], "batches": log, "seconds": time.time() - started}
    (args.work / f"{args.tool}.json").write_text(json.dumps(out, allow_nan=False))
    print(f"{args.tool}: {len(estimates)} fitted frames of {len(samples)} in {time.time() - started:.0f} s", flush=True)


def merge(args):
    """Replay tracks from the tracked instruments (``finalize``); the pad comes from the anchor tracks."""
    layout = json.loads((args.work / "layout.json").read_text())
    template = json.loads(args.anchors.read_text())
    hands = Hands(args.hands)
    times = layout["times"]
    step = layout["sampled_indices"][1] - layout["sampled_indices"][0]
    tools = {}
    for name in ("needle_holder", "forceps", "scalpel_handle"):
        path = args.work / f"{name}.json"
        if not path.exists():
            tools[name] = {"anchors": [], "length_m": template["tools"][name].get("length_m"), "max_gap_frames": 0}
            continue
        track = json.loads(path.read_text())
        model = instrument_geometry(name, track["length_m"])
        fits = {row["index"]: Pose.from_anchor(row) for row in track["anchors"] if row["source"] == "silhouette"}
        offset = track.get("tip_offset_m") or float(np.linalg.norm(
            np.subtract(track["anchors"][0]["tip_m"], track["anchors"][0]["position_m"])))
        rows = finalize(fits, hands, model, offset, track["max_gap_frames"], step, len(times))
        tools[name] = {"anchors": sorted(rows, key=lambda r: r["index"]), "length_m": track["length_m"],
                       "max_gap_frames": track["max_gap_frames"]}
    result = {"session": template.get("session"), "frames": len(times), "time_s": [times[0], times[-1]],
              "holdout_cameras": [], "pad": template["pad"], "tools": tools}
    args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    for name, track in tools.items():
        kinds = {}
        for row in track["anchors"]:
            kinds[row["source"]] = kinds.get(row["source"], 0) + 1
        print(f"{name}: {kinds}")
    print(f"-> {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    lay = sub.add_parser("layout")
    lay.add_argument("session", type=Path)
    lay.add_argument("hands", type=Path, help="hand track (hands3d or MANO npz) whose timeline and camera offsets to use")
    lay.add_argument("template", type=Path, help="layout whose camera crops to reuse")
    lay.add_argument("work", type=Path)
    lay.add_argument("--step", type=int, default=2)
    trk = sub.add_parser("track")
    trk.add_argument("session", type=Path)
    trk.add_argument("hands", type=Path, help="MANO npz on the layout timeline")
    trk.add_argument("work", type=Path)
    trk.add_argument("anchors", type=Path, help="trajectory JSON with a pose of the instrument at --anchor-time")
    trk.add_argument("--tool", required=True, choices=["needle_holder", "forceps", "scalpel_handle"])
    trk.add_argument("--anchor-time", type=float, nargs="*", default=[],
                     help="times (s) at which the anchor tracks give this instrument's pose")
    trk.add_argument("--anchor-marks", type=Path,
                     help="JSON list of {time_s, tools: {name: {camera: {tip, back, axis}}}} native-pixel marks")
    trk.add_argument("--checkpoint", type=Path, default=Path("data/models/sam3.1/sam3.1_multiplex.pt"))
    trk.add_argument("--device", default="cuda:0")
    trk.add_argument("--batch", type=int, default=10, help="sampled frames tracked per SAM 3.1 session")
    trk.add_argument("--workers", type=int, default=24)
    trk.add_argument("--temporal-sweeps", type=int, default=2)
    trk.add_argument("--time-range", type=float, nargs=2, metavar=("START", "END"),
                     help="track only this part of the take (s); anchors must lie inside it")
    mrg = sub.add_parser("merge")
    mrg.add_argument("work", type=Path)
    mrg.add_argument("anchors", type=Path, help="trajectory JSON providing the pad")
    mrg.add_argument("--hands", type=Path, required=True, help="MANO npz on the layout timeline")
    mrg.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    if args.command == "layout":
        session = Session(args.session)
        with np.load(args.hands, allow_pickle=False) as file:
            hands = {k: file[k] for k in ("times", "cameras", "offsets")}
        layout = make_layout(session, hands, json.loads(args.template.read_text()), args.step)
        args.work.mkdir(parents=True, exist_ok=True)
        (args.work / "layout.json").write_text(json.dumps(layout))
        frames = args.work / "frames"
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda name: extract(session.cameras[name], layout["cameras"][name],
                                               layout["sampled_indices"], frames), layout["cameras"]))
        print(f"Layout of {len(layout['sampled_indices'])} frames x {len(layout['cameras'])} cameras in {args.work}")
    elif args.command == "track":
        track_tool(args)
    else:
        merge(args)


if __name__ == "__main__":
    main()
