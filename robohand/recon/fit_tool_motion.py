"""Fit the needle holder with calibrated views and optionally reserve a validation view.

Each frame is fitted on its own first. Temporal passes then refit every accepted frame near its pose with a
robust penalty toward the time-weighted interpolation of its fitted neighbours (``--temporal-sweeps``,
alternating halves so each half sees fixed neighbours). On the 04_incision_suturing take (rgb4k_3 held
out, 173 masks) it cut the 95th-percentile frame-to-frame rotation of the fit from 42 to 27 degrees and,
after ``refine_tool_roll``, lowered the holdout tip error by 2.0 px and the contour distance by 0.27 px
(paired 95% CIs exclude zero), compared with the three-frame blend it replaced. After ``smooth_tools`` the
difference was no longer significant.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .tool_silhouettes import NeedleHolderGeometry, Pose, cost, fit_pose, interpolate, load_views, measure_pose, pose_at
from .session import Session

NAME = "needle_holder"
MODEL = None
NEIGHBOUR_FRAMES = 7          # farthest fitted neighbour used for the temporal prediction


def hand_seed(anchors, index, hand_center, hand_rotation):
    """Move the grip with the current hand while preserving the two measured endpoints."""
    indices = [row["index"] for row in anchors]
    after = np.searchsorted(indices, index, side="right")
    if after == 0 or after == len(anchors) or indices[after - 1] == index:
        return None
    low, high = indices[after - 1], indices[after]
    samples = [low, index, high]
    if not (np.isfinite(hand_center[samples]).all() and np.isfinite(hand_rotation[samples]).all()):
        return None
    rotations = Rotation.from_matrix(hand_rotation[samples])
    endpoints = []
    for frame, row, orientation in zip((low, high), anchors[after - 1:after + 1], (rotations[0], rotations[2])):
        pose = Pose.from_anchor(row)
        inverse = orientation.inv()
        endpoints.append(Pose(inverse.apply(pose.position - hand_center[frame]), inverse * pose.rotation, pose.opening))
    grip = interpolate(*endpoints, (index - low) / (high - low))
    return Pose(hand_center[index] + rotations[1].apply(grip.position), rotations[1] * grip.rotation, grip.opening)


@dataclass
class MotionTask:
    index: int
    seeds: list[Pose]
    views: list
    reference_cameras: frozenset[str]


def initialize_worker():
    global MODEL
    cv2.setNumThreads(1)
    MODEL = NeedleHolderGeometry()


def view_evidence(views, model, pose):
    vertices = model.world_vertices(pose)
    return {v.camera.name: v.measure(v.render(model, vertices), limit=45.) for v in views}


def supporting_views(evidence):
    return [name for name, (iou, rim) in evidence.items() if iou >= .12 and rim <= 20.]


def optimize(task):
    model = MODEL
    scored = sorted(((cost(task.views, model, candidate), candidate) for candidate in task.seeds), key=lambda x: x[0])
    baseline = cost(task.views, model, task.seeds[0])
    _, seed = scored[0]
    pose, usable = fit_pose(model, task.views, seed)
    loss = cost(task.views, model, pose)
    if len(scored) > 1 and (not usable or loss > 1.05):
        retry, retry_ok = fit_pose(model, task.views, scored[1][1])
        retry_loss = cost(task.views, model, retry)
        if retry_ok and (not usable or retry_loss < loss):
            pose, loss, usable = retry, retry_loss, True
    evidence = view_evidence(task.views, model, pose)
    supported = supporting_views(evidence)
    reference = [v for v in task.views if v.camera.name in task.reference_cameras]
    consistent = not reference or cost(reference, model, pose) <= cost(reference, model, task.seeds[0]) + .13
    accepted = usable and loss <= 1.33 and baseline - loss >= .03 and len(supported) >= 4 and consistent
    return pose, {"index": task.index, "views": list(evidence), "supported_views": supported,
                  "baseline_loss": baseline, "refined_loss": loss, "accepted": bool(accepted)}


def neighbour_prediction(poses, times, index):
    """Time-weighted interpolation between the nearest fitted frames on both sides, or None at a run end."""
    before = next((j for j in range(index - 1, index - 1 - NEIGHBOUR_FRAMES, -1) if j in poses), None)
    after = next((j for j in range(index + 1, index + 1 + NEIGHBOUR_FRAMES) if j in poses), None)
    if before is None or after is None:
        return None
    return interpolate(poses[before], poses[after], (times[index] - times[before]) / (times[after] - times[before]))


@dataclass
class TemporalTask:
    index: int
    pose: Pose
    prior: Pose
    views: list
    rotation_weight: float
    position_weight: float


def temporal_refit(task):
    model = MODEL
    pose, usable = fit_pose(model, task.views, task.pose, task.prior, task.rotation_weight,
                            task.position_weight, local=True)
    if usable and len(supporting_views(view_evidence(task.views, model, pose))) >= 4:
        return pose
    return task.pose


def temporal_passes(pool, estimates, tasks, times, sweeps, rotation_weight, position_weight):
    views = {task.index: task.views for task in tasks}
    order = sorted(estimates)
    for _ in range(sweeps):
        for parity in (0, 1):
            jobs = []
            for i in order[parity::2]:
                prior = neighbour_prediction(estimates, times, i)
                if prior is not None:
                    jobs.append(TemporalTask(i, estimates[i], prior, views[i], rotation_weight, position_weight))
            for job, pose in zip(jobs, pool.map(temporal_refit, jobs)):
                estimates[job.index] = pose
    return estimates


def reproject_tip(session, model, tracks, check):
    camera = session.cameras[check["camera"]]
    pose = pose_at(tracks["anchors"], check["index"], tracks["max_gap_frames"])
    if pose is None:
        return None
    model.world_vertices(pose)
    tips = [model.model.site(name).id for name in ("tip_a", "tip_b")]
    delta = camera.project(model.data.site_xpos[tips].mean(axis=0)) - check["tip_native_px"]
    return {"dx_native_px": float(delta[0]), "dy_native_px": float(delta[1]),
            "error_px_at_focal_1000": float(np.linalg.norm(delta) * 1000 / camera.focal)}


def refine(session, baseline, layout, observations, hands, landmarks, workers,
           temporal_sweeps=2, rotation_weight=.1, position_weight=.05):
    holdout = set(baseline["holdout_cameras"])
    references = frozenset(layout["reference_cameras"])
    windows = layout["windows"]
    original = baseline["tools"][NAME]
    anchors = original["anchors"]
    old_indices = {r["index"] for r in anchors}
    hand_center = hands["mano_vertices"][:, 1].mean(axis=1)
    hand_rotation = hands["palm_rotation"][:, 1]
    tasks = []
    model = NeedleHolderGeometry()
    for index, views in sorted(observations.items()):
        train = [v for name, v in views.items() if name not in holdout]
        if len(train) < 4 or not any(a <= index <= b for a, b in windows):
            continue
        initial = pose_at(anchors, index, original["max_gap_frames"])
        if initial is None:
            continue
        evidence = view_evidence(train, model, initial)
        # Reject gross mismatches where the narrow shaft is mistaken for background.
        train = [v for v in train if v.camera.name in references
                 or evidence[v.camera.name][0] >= .06 or evidence[v.camera.name][1] <= 23.]
        if len(train) < 4:
            continue
        grip = hand_seed(anchors, index, hand_center, hand_rotation)
        tasks.append(MotionTask(index, [initial, grip] if grip is not None else [initial], train, references))

    estimates = {}
    attempts = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as pool:
        for task, (pose, entry) in zip(tasks, pool.map(optimize, tasks)):
            attempts.append(entry)
            if entry["accepted"]:
                estimates[task.index] = pose
            print(f"{task.index:03d} {entry['baseline_loss']:.3f} -> {entry['refined_loss']:.3f}"
                  f"{' fit' if entry['accepted'] else ''}", flush=True)
        temporal_passes(pool, estimates, tasks, np.asarray(layout["times"]), temporal_sweeps,
                        rotation_weight, position_weight)
        print(f"Temporal prior: {temporal_sweeps} passes over {len(estimates)} frames", flush=True)

    records = {entry["index"]: entry for entry in attempts}
    rows = {row["index"]: row for row in anchors}
    offset = np.linalg.norm(np.asarray(anchors[0]["tip_m"]) - anchors[0]["position_m"])
    for task in tasks:
        i = task.index
        if i not in estimates:
            continue
        pose = estimates[i]
        records[i]["supported_views"] = supporting_views(view_evidence(task.views, model, pose))
        row = pose.anchor(i, "silhouette", offset)
        row["fit_views"] = records[i]["views"]
        rows[i] = row
    updated = {**original, "anchors": [rows[i] for i in sorted(rows)]}
    holdout_checks = []
    for index, views in sorted(observations.items()):
        if not any(a <= index <= b for a, b in windows):
            continue
        for name, view in views.items():
            if name in holdout:
                before, after = [pose_at(x["anchors"], index, x["max_gap_frames"]) for x in (original, updated)]
                holdout_checks.append({"camera": name, "index": index, "before": measure_pose(model, view, before),
                                       "after": measure_pose(model, view, after)})
    tip_checks = []
    for check in landmarks:
        if check["camera"] not in holdout:
            raise ValueError("Tip validation must use a held-out camera")
        tip_checks.append({**check, "before": reproject_tip(session, model, original, check),
                           "after": reproject_tip(session, model, updated, check)})
    result = {**baseline, "tools": {**baseline["tools"], NAME: updated}}
    report = {"windows": windows, "holdout_cameras": sorted(holdout), "accepted": sorted(estimates),
              "temporal_prior": {"sweeps": temporal_sweeps, "rotation_weight": rotation_weight,
                                 "position_weight": position_weight},
              "added": sorted(set(estimates) - old_indices), "attempts": attempts,
              "holdout_masks": holdout_checks, "holdout_tip_landmarks": tip_checks,
              "additional_cameras": sorted(set(layout["cameras"]) - holdout - references)}
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("bundle", type=Path, help="Directory containing the synchronized seed, layout, and masks")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--all-views", action="store_true",
                        help="Fit every configured camera, including the former holdout")
    parser.add_argument("--temporal-sweeps", type=int, default=2, help="Refit passes toward the neighbours' interpolation")
    parser.add_argument("--rotation-prior", type=float, default=.1, help="Weight per 10 degrees from the prediction")
    parser.add_argument("--position-prior", type=float, default=.05, help="Weight per 5 mm from the prediction")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.temporal_sweeps < 1 or min(args.rotation_prior, args.position_prior) < 0:
        parser.error("Use at least one temporal sweep and nonnegative prior weights")
    cv2.setNumThreads(1)
    session = Session(args.session)
    baseline = json.loads((args.bundle / "seven-view-seed.json").read_text())
    layout = json.loads((args.bundle / "seven-view-layout.json").read_text())
    holdout = set(baseline["holdout_cameras"])
    references = set(layout["reference_cameras"])
    cameras = layout["cameras"]
    if args.all_views:
        baseline = {**baseline, "holdout_cameras": []}
        holdout = set()
    fitting = set(cameras) - holdout
    if not args.all_views and (not holdout or not holdout.issubset(cameras) or len(fitting) != 7):
        parser.error("The seven-view layout must have seven fitting cameras and a separate holdout")
    if len(references) != 3 or not references.issubset(fitting):
        parser.error("The three reference cameras must be among the fitting cameras")
    observations = load_views(session, cameras, args.bundle / "seven-view-masks")
    landmarks = [] if args.all_views else json.loads((args.bundle / "seven-view-holdout-tips.json").read_text())
    with np.load(args.trajectory, allow_pickle=False) as hands:
        if len(hands["times"]) != baseline["frames"] or not np.allclose(hands["times"], layout["times"], atol=1e-6, rtol=0):
            parser.error("Trajectory, seed, and RGB layout must use the same frame times")
        refined, report = refine(session, baseline, layout, observations, hands, landmarks, args.workers,
                                 args.temporal_sweeps, args.rotation_prior, args.position_prior)
    for path, data in ((args.out, refined), (args.report, report)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Accepted {len(report['accepted'])} fits, including {len(report['added'])} extra frames", flush=True)


if __name__ == "__main__":
    main()
