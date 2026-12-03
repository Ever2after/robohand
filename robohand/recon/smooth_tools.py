"""Apply time-symmetric smoothing to the recorded instrument replay poses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ..sim.tool_replay import sample_pose
from .smooth_mano import smooth_rotations


def smooth_instrument(track, frames, sigma_frames):
    anchors = track["anchors"]
    indices = np.array([row["index"] for row in anchors], dtype=int)
    if not len(indices) or all(row["source"] == "static_park" for row in anchors):
        return track
    if indices[0] < 0 or indices[-1] >= frames or np.any(np.diff(indices) <= 0):
        raise ValueError("Instrument anchors must be in increasing frame order")

    # Sample the original replay to preserve its visibility and interpolation rules.
    active = {}
    for index in range(frames):
        pose, status = sample_pose(anchors, indices, index, track["max_gap_frames"])
        if pose is not None and status != "parked":
            active[index] = (pose, status)
    if not active:
        return track

    first = next(row for row in anchors if row["source"] != "static_park")
    offset = np.linalg.norm(np.asarray(first["tip_m"]) - first["position_m"])
    samples = np.array(list(active))
    runs = np.split(samples, np.flatnonzero(np.diff(samples) > 1) + 1)
    rows = {row["index"]: row for row in anchors}
    for run in runs:
        if len(run) < 2:
            continue
        poses = [active[index][0] for index in run]
        positions, quaternions, opening = (np.asarray(values) for values in zip(*poses))
        rotations = Rotation.from_quat(quaternions, scalar_first=True).as_matrix()
        # Keep the tip fixed to the rigid body when smoothing its rotation and translation.
        tips = positions + offset * rotations[:, :, 0]
        filtered_tip = gaussian_filter1d(tips, sigma_frames, axis=0, mode="nearest", truncate=3)
        filtered_opening = gaussian_filter1d(opening.astype(float), sigma_frames, mode="nearest", truncate=3)
        filtered_rotation = smooth_rotations(rotations, sigma_frames)
        axis = filtered_rotation[:, :, 0]
        quaternions = Rotation.from_matrix(filtered_rotation).as_quat(scalar_first=True)
        for i, frame in enumerate(run):
            rows[frame] = {
                "index": int(frame), "source": "smoothed", "before_smoothing": active[frame][1],
                "position_m": (filtered_tip[i] - offset * axis[i]).tolist(),
                "tip_m": filtered_tip[i].tolist(), "axis": axis[i].tolist(),
                "quaternion_wxyz": quaternions[i].tolist(), "opening_deg": float(filtered_opening[i]),
            }

    # A separate run remains hidden even when newly materialized samples are close.
    return {**track, "anchors": [rows[i] for i in sorted(rows)], "max_gap_frames": 1}


def smooth_tracks(tracks, sigma_frames):
    if not np.isfinite(sigma_frames) or sigma_frames <= 0:
        raise ValueError("sigma_frames must be positive")
    tools = {name: smooth_instrument(track, tracks["frames"], sigma_frames)
             for name, track in tracks["tools"].items()}
    return {**tracks, "tools": tools, "tool_smoothing_sigma_frames": sigma_frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--sigma-frames", type=float, default=1.25)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.trajectory.resolve():
        parser.error("--out must differ from the input trajectory")
    if not np.isfinite(args.sigma_frames) or args.sigma_frames <= 0:
        parser.error("--sigma-frames must be positive")
    result = smooth_tracks(json.loads(args.trajectory.read_text()), args.sigma_frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tool-smoothing-", dir=args.out.parent) as tmp:
        path = Path(tmp) / "smoothed.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        path.replace(args.out)
    print(f"Smoothed instrument tracks (sigma {args.sigma_frames:g} frames) to {args.out}")


if __name__ == "__main__":
    main()
