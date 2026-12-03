"""Refine needle-holder roll with visible ring cues and hand-relative continuity."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .fit_tool_motion import NAME, reproject_tip
from .session import Camera, Session
from .tool_silhouettes import NeedleHolderGeometry, Pose, cost, huber, load_views, measure_pose, pose_at
from ..sim.needle_holder import NeedleHolderSpec

AXIS = np.array([1., 0., 0.])
SPEC = NeedleHolderSpec()
T = np.arange(48) * (2 * np.pi / 48)
RIM_RING = .0005 * np.column_stack((SPEC.ring_inner_long * np.cos(T),
                                    SPEC.ring_inner_short * np.sin(T), np.zeros(len(T))))
WIRE_RING = RIM_RING + .0005 * SPEC.ring_wire * np.column_stack((np.cos(T), np.sin(T), np.zeros(len(T))))
MODEL = None


@dataclass
class Cue:
    camera: Camera
    scale: np.ndarray
    origin: np.ndarray
    center: np.ndarray | None
    rim: np.ndarray
    inner: bool
    weight: float

    @property
    def focal_scale(self):
        return 1000 / (self.camera.focal * float(np.mean(self.scale)))

    def project(self, points):
        return (self.camera.project(points) - self.origin) * self.scale


def manual_cues(session, layout, marks):
    result = defaultdict(list)
    for mark in marks:
        name = mark["camera"]
        crop = layout["cameras"][name]
        center = np.asarray(mark["center_px"], float) if "center_px" in mark else None
        rim = np.asarray(mark.get("rim_px", []), float).reshape(-1, 2)
        if center is None and len(rim) < 3:
            raise ValueError("A ring annotation needs a center or at least three rim points")
        result[int(mark["index"])].append(Cue(session.cameras[name], np.asarray(crop["scale"]),
                                              np.asarray(crop["origin"]), center, rim, False,
                                              1. if center is not None else .65))
    return result


def mask_cue(view):
    if view.ring_center is None:
        return None
    contours, hierarchy = cv2.findContours(view.mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for outline, (_, _, _, parent) in sorted(zip(contours, hierarchy[0]),
                                              key=lambda item: cv2.contourArea(item[0]), reverse=True):
        if parent == -1 or len(outline) < 12:
            continue
        center, size, angle = cv2.fitEllipse(outline)
        if np.linalg.norm(np.asarray(center) - view.ring_center) > 4 or min(size) < 8:
            continue
        ellipse = cv2.ellipse2Poly(tuple(np.rint(center).astype(int)), tuple(np.rint(np.asarray(size) / 2).astype(int)),
                                   int(angle), 0, 360, 10)
        outline = outline.reshape(-1, 2)
        sample = outline[np.linspace(0, len(outline), 24, endpoint=False, dtype=int)]
        deviation = np.linalg.norm(sample[:, None] - ellipse[None, :], axis=-1).min(axis=1).mean()
        if deviation <= 2.6:
            return Cue(view.camera, view.scale, view.origin, np.asarray(center), sample, True, .35)
    return None


def ring_positions(model):
    sites = model.data.site_xpos[model.ring_sites]
    body_ids = model.model.site_bodyid[model.ring_sites]
    axes = model.data.xmat[body_ids].reshape(2, 3, 3)
    inner = RIM_RING @ axes.transpose(0, 2, 1) + sites[:, None]
    wire = WIRE_RING @ axes.transpose(0, 2, 1) + sites[:, None]
    return sites, inner, wire


def cue_errors(cue, sites, inner, wire):
    center_error = None
    rim_error = None
    if cue.center is not None:
        center_error = np.linalg.norm(cue.project(sites) - cue.center, axis=-1) * cue.focal_scale
    if len(cue.rim):
        curve = cue.project(inner if cue.inner else wire)
        start = curve[:, :, None, :]
        direction = np.roll(curve, -1, axis=1)[:, :, None, :] - start
        delta = cue.rim[None, None] - start
        along = (delta * direction).sum(axis=-1) / np.maximum((direction ** 2).sum(axis=-1), 1e-10)
        dist = np.linalg.norm(delta - np.clip(along, 0, 1)[..., None] * direction, axis=-1)
        rim_error = dist.min(axis=1).mean(axis=1) * cue.focal_scale
    return center_error, rim_error


def wrap(degrees):
    return (degrees + 180) % 360 - 180


def hand_relative_basis(rotations, palms):
    relative = palms.inv() * Rotation.concatenate(rotations)
    axes = relative.apply(AXIS)
    basis = [relative[0]]
    for before, after in zip(axes[:-1], axes[1:]):
        cross = np.cross(before, after)
        norm = np.linalg.norm(cross)
        dot = np.dot(before, after)
        if norm > 1e-10:
            swing = Rotation.from_rotvec(cross * (np.arctan2(norm, dot) / norm))
        elif dot < 0:
            swing = Rotation.from_rotvec(basis[-1].apply([0., np.pi, 0.]))
        else:
            swing = Rotation.identity()
        basis.append(swing * basis[-1])
    basis = Rotation.concatenate(basis)
    quat = (basis.inv() * relative).as_quat(scalar_first=True)
    return palms * basis, wrap(np.degrees(2 * np.arctan2(quat[:, 1], quat[:, 0])))


def select_path(scores, angles, confidence, times, strength):
    previous = np.empty(scores.shape, dtype=int)
    accumulated = scores[0]
    for index, elapsed in enumerate(np.diff(times), start=1):
        reliability = min(confidence[index - 1], confidence[index])
        weight = strength * (1. - .76 * reliability)
        speed = np.abs(wrap(angles[index - 1, :, None] - angles[index, None, :])) / (600 * elapsed)
        # A single corrupt mask can overpower a linear penalty and cause a
        # one-frame reversal. Penalize high speeds more strongly across weak
        # observations, while leaving well-observed fast rolls feasible.
        sudden = .9 * strength * (1. - reliability) ** 2 * np.maximum(speed - 1., 0.) ** 2
        transitions = accumulated[:, None] + weight * huber(speed) + sudden
        previous[index] = transitions.argmin(axis=0)
        accumulated = scores[index] + transitions.min(axis=0)
    path = np.empty(len(scores), dtype=int)
    path[-1] = accumulated.argmin()
    for index in range(len(path) - 1, 0, -1):
        path[index - 1] = previous[index, path[index]]
    return path


def init_worker():
    global MODEL
    cv2.setNumThreads(1)
    MODEL = NeedleHolderGeometry()


def emissions(job):
    pose, basis, original_angle, angles, views, cues = job
    data = np.empty(len(angles))
    ring = np.zeros((len(cues), len(angles)))
    for col, angle in enumerate(angles):
        rotation = basis * Rotation.from_rotvec(np.radians(angle) * AXIS)
        proposal = Pose(pose.position, rotation, pose.opening)
        data[col] = cost(views, MODEL, proposal) if views else 0.
        if not views and cues:
            MODEL.world_vertices(proposal)
        if cues:
            points = ring_positions(MODEL)
            for row, cue in enumerate(cues):
                center, rim = cue_errors(cue, *points)
                error = rim if center is None else center if rim is None else .5 * (center + rim)
                ring[row, col] = error.min()
    return data, ring


def score(job, data, ring, usable=None):
    _, _, baseline, angles, _, cues = job
    if usable is None:
        # An automatic hole can come from a shank or mask artifact. Give it weight
        # only if the modeled ring can reach its image neighborhood at some roll.
        usable = [i for i, cue in enumerate(cues) if not cue.inner or ring[i].min() <= 9.]
    prior = .025 * (1. - np.cos(np.radians(wrap(angles - baseline))))
    total = data + prior
    if not usable:
        return total, 0., usable
    weights = np.array([cues[i].weight for i in usable])
    penalties = huber(ring[usable] / 4.5)
    total += .32 * (weights @ penalties) / max(1., weights.sum())
    # Require agreement and a well localized angular mode before loosening the
    # temporal prior. A visible but ambiguous ring is still a weak roll reference.
    ring_joint = weights @ ring[usable] / weights.sum()
    best = int(ring_joint.argmin())
    alternative = np.abs(wrap(angles - angles[best])) >= 45.
    separation = ring_joint[alternative].min() - ring_joint[best] if alternative.any() else 0.
    confidence = min(1., weights.sum() / 1.65) * np.clip(separation / 4.5, 0, 1)
    if ring_joint[best] > 7.:
        confidence *= 7. / ring_joint[best]
    return total, float(confidence), usable


def refine_run(poses, palms, times, views, cues, strength, pool):
    basis, baseline = hand_relative_basis([p.rotation for p in poses], Rotation.from_matrix(palms))
    grid = np.tile(np.arange(-180., 180., 6.), (len(poses), 1))
    jobs = list(zip(poses, basis, baseline, grid, views, cues))
    evaluated = list(pool.map(emissions, jobs, chunksize=2))
    details = [score(job, *values) for job, values in zip(jobs, evaluated)]
    scores, confidence, usable = zip(*details)
    indices = np.arange(len(poses))
    choice = select_path(np.asarray(scores), grid, confidence, times, strength)
    coarse = grid[indices, choice]
    fine = coarse[:, None] + np.arange(-6., 7., 2.)
    jobs = list(zip(poses, basis, baseline, fine, views, cues))
    evaluated = pool.map(emissions, jobs, chunksize=2)
    fine_scores = [score(job, *values, valid)[0] for job, values, valid in zip(jobs, evaluated, usable)]
    choice = select_path(np.asarray(fine_scores), fine, confidence, times, strength)
    angles = fine[indices, choice]
    rotations = basis * Rotation.from_rotvec(np.radians(angles)[:, None] * AXIS)
    result = [Pose(p.position, r, p.opening) for p, r in zip(poses, rotations)]
    return result, baseline, angles, confidence


def refine(session, baseline, layout, observations, fit_report, hands, marks, strength, workers):
    times = np.asarray(layout["times"])
    if (len(times) != baseline["frames"] or not np.allclose(times[[0, -1]], baseline["time_s"])
            or hands["times"].shape != times.shape
            or not np.allclose(hands["times"], times, atol=1e-8, rtol=0) or np.any(np.diff(times) <= 0)):
        raise ValueError("The hand, tool and camera timelines differ")
    holdout = set(baseline["holdout_cameras"])
    selected = {row["index"]: row["views"] for row in fit_report["attempts"]}
    manual = manual_cues(session, layout, marks)
    track = baseline["tools"][NAME]
    anchors = track["anchors"]
    offset = np.linalg.norm(np.asarray(anchors[0]["tip_m"]) - anchors[0]["position_m"])
    rows = {row["index"]: row for row in anchors}
    fitted = [pose_at(anchors, index, track["max_gap_frames"]) for index in range(len(times))]
    palms = hands["palm_rotation"][:, 1]
    active = np.flatnonzero([p is not None and np.isfinite(palms[i]).all() and
                             rows.get(i, {}).get("source") != "static_park" for i, p in enumerate(fitted)])
    runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    log = []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, mp_context=get_context("spawn")) as pool:
        for run in runs:
            if len(run) < 2:
                continue
            views, cues = [], []
            for index in run:
                per_frame = observations.get(index, {})
                chosen = [per_frame[name] for name in selected.get(index, []) if name not in holdout]
                reviewed = [cue for cue in manual[index] if cue.camera.name not in holdout]
                names = {cue.camera.name for cue in reviewed}
                auto = [mask_cue(view) for view in chosen if view.camera.name not in names]
                views.append(chosen)
                cues.append(reviewed + [cue for cue in auto if cue is not None])
            result, initial, angles, confidence = refine_run([fitted[i] for i in run], palms[run], times[run],
                                                             views, cues, strength, pool)
            for index, pose, before, after, certainty in zip(run, result, initial, angles, confidence):
                rows[int(index)] = pose.anchor(int(index), "roll_refined", offset)
                log.append({"index": int(index), "time_s": float(times[index]), "confidence": certainty,
                            "roll_before_deg": float(before), "roll_after_deg": float(wrap(after))})
    updated = {**track, "anchors": [rows[index] for index in sorted(rows)]}
    output = {**baseline, "tools": {**baseline["tools"], NAME: updated},
              "tool_roll_regularization": strength}
    return output, validate(session, observations, manual, holdout, track, updated, fit_report, log)


def validate(session, observations, manual, holdout, before, after, fit_report, log):
    model = NeedleHolderGeometry()

    def sample(track, i):
        return pose_at(track["anchors"], i, track["max_gap_frames"])

    rings, masks = [], []
    for row in log:
        i = row["index"]
        a, b = (sample(track, i) for track in (before, after))
        for cue in manual[i]:
            if cue.camera.name in holdout:
                values = []
                for pose in (a, b):
                    model.world_vertices(pose)
                    center, rim = cue_errors(cue, *ring_positions(model))
                    values.append(float((rim if center is None else center).min()))
                rings.append({"index": i, "camera": cue.camera.name,
                              "feature": "rim" if cue.center is None else "center",
                              "before_px_at_focal_1000": values[0], "after_px_at_focal_1000": values[1]})
        for name, view in observations.get(i, {}).items():
            if name in holdout:
                masks.append({"index": i, "camera": name, "before": measure_pose(model, view, a),
                              "after": measure_pose(model, view, b)})
    tips = [{**check,
             "before": reproject_tip(session, model, before, check),
             "after": reproject_tip(session, model, after, check)}
            for check in fit_report["holdout_tip_landmarks"]]
    return {"trajectory": log, "holdout_rings": rings, "holdout_masks": masks, "holdout_tips": tips}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("hands", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--ring-marks", type=Path)
    parser.add_argument("--strength", type=float, default=.24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.strength) or args.strength < 0 or args.workers < 1:
        parser.error("Strength must be nonnegative and workers must be positive")
    if len({path.resolve() for path in (args.baseline, args.out, args.report)}) != 3:
        parser.error("The baseline and output paths must be distinct")
    cv2.setNumThreads(1)
    session = Session(args.session)
    layout = json.loads((args.bundle / "seven-view-layout.json").read_text())
    report = json.loads((args.bundle / "seven-view-validation.json").read_text())
    baseline = json.loads(args.baseline.read_text())
    marks = json.loads(args.ring_marks.read_text()) if args.ring_marks else []
    observations = load_views(session, layout["cameras"], args.bundle / "seven-view-masks")
    print(f"Loaded observations for {len(observations)} frames", flush=True)
    with np.load(args.hands, allow_pickle=False) as hands:
        result, validation = refine(session, baseline, layout, observations, report, hands,
                                    marks, args.strength, args.workers)
    write_json(args.out, result)
    write_json(args.report, validation)
    print(f"Refined roll on {len(validation['trajectory'])} frames")


if __name__ == "__main__":
    main()
