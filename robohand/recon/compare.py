"""Compare hand reconstruction tracks on the same RGB-D timestamps and joints.

Keypoints are compared against the depth surface (``validate.check_many``). Tracks with MANO meshes are
also compared mesh-to-surface (``validate.check_mesh``), which is the measure to rank MANO fits by; pass
``--hand-masks <tool-fit bundle>`` to restrict the depth to SAM hand pixels. ``jitter`` is the 95th
percentile of the joints' second difference (mm per frame squared).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from robohand.recon.session import Session
from robohand.recon.validate import GROUPS, check_many, check_mesh, load_hand_masks

MESH_KEYS = ("mano_vertices", "mano_faces")


def metrics(records, members, common_distance, common_seen):
    distance = records["distance"][..., members][common_distance[..., members]] * 1000
    free = records["free"][..., members][common_seen[..., members]]
    return {
        "n": int(len(distance)),
        "median_mm": float(np.median(distance)) if distance.size else None,
        "p90_mm": float(np.percentile(distance, 90)) if distance.size else None,
        "over_20mm_pct": float(100 * (distance > 20).mean()) if distance.size else None,
        "free_space_pct": float(100 * free.mean()) if free.size else None,
        "free_space_n": int(len(free)),
    }


def jitter(track):
    joints = track["joints"]
    acceleration = np.linalg.norm(joints[2:] - 2 * joints[1:-1] + joints[:-2], axis=-1) * 1000
    acceleration = acceleration[np.isfinite(acceleration)]
    return {"joint_acceleration_mm_p50": float(np.median(acceleration)),
            "joint_acceleration_mm_p95": float(np.percentile(acceleration, 95))} if acceleration.size else {}


def compare(session, tracks, every=4, max_speed=0.1, hand_masks=None):
    reference = next(iter(tracks.values()))
    times = reference["times"]
    common = np.ones(reference["valid"].shape, dtype=bool)
    for name, result in tracks.items():
        if (result["times"].shape != times.shape or not np.allclose(result["times"], times, atol=1e-6, rtol=0)
                or not np.array_equal(result["cameras"], reference["cameras"])):
            raise ValueError(f"{name}: reconstructions must use the same timeline and cameras")
        joints = result["joints"]
        valid = result["valid"] & np.isfinite(joints).all(-1)
        speed = np.linalg.norm(np.gradient(joints, times, axis=0), axis=-1)
        common &= valid & (speed < max_speed)

    if not common[::every].any():
        raise ValueError("No jointly valid, slowly moving landmarks at the sampled frames")
    reports = check_many(session, list(tracks.values()), every=every, selection=common)
    results = dict(zip(tracks, reports))
    common_distance = np.logical_and.reduce([np.isfinite(r["distance"]) for r in results.values()])
    common_seen = np.logical_and.reduce([r["seen"] for r in results.values()])
    if not common_distance.any():
        raise ValueError("No common landmarks could be measured against the depth point clouds")
    meshes = {name: track for name, track in tracks.items() if all(key in track for key in MESH_KEYS)}
    report = {
        "time_s": [float(times[0]), float(times[-1])],
        "frames": len(times), "depth_stride": every, "max_speed_mps": max_speed,
        "cameras": reference["cameras"].tolist(),
        "depth_cameras": next(iter(results.values()))["cameras"],
        "depth_timing_reference": next(iter(tracks)),
        "methods": {
            name: {
                "valid_joint_pct": float(100 * tracks[name]["valid"].mean()),
                "groups": {group: metrics(records, members, common_distance, common_seen)
                           for group, members in GROUPS.items()},
                "jitter": jitter(tracks[name]),
            }
            for name, records in results.items()
        },
    }
    if meshes:
        report["mesh"] = check_mesh(session, meshes, every, hand_masks)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--results", nargs="+", default=["hands3d.npz", "hands3d_wilor.npz", "hands3d_wilor_mano.npz"])
    parser.add_argument("--every", type=int, default=4)
    parser.add_argument("--max-speed", type=float, default=0.1)
    parser.add_argument("--hand-masks", type=Path, help="tool-fit bundle whose SAM hand masks limit the mesh check's depth")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.every < 1 or not np.isfinite(args.max_speed) or args.max_speed <= 0:
        parser.error("--every and --max-speed must be positive")
    session = Session(args.session)
    tracks = {}
    for name in args.results:
        with np.load(session.recon / name, allow_pickle=False) as file:
            keys = ("times", "joints", "valid", "cameras", "offsets") + tuple(k for k in MESH_KEYS if k in file)
            tracks[name] = {key: file[key] for key in keys}
    masks = load_hand_masks(args.hand_masks) if args.hand_masks else None
    report = compare(session, tracks, args.every, args.max_speed, masks)
    rendered = json.dumps({"session": session.folder.name, **report}, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
