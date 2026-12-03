"""Compare needle-holder trajectories on a held-out camera, frame by frame.

    python -m robohand.recon.compare_tools <session> <bundle> reference.json other.json ... \
        --holdout-masks <bundle>/rgb4k_3-needle_holder-eight-view.npz --hands <mano npz> --out report.json

The first trajectory is the reference. Every trajectory gets, on the held-out camera: mask IoU and contour
distance (hand-occluded pixels excluded, px at focal 1000), tip landmark reprojection and ring marks; on the
30 fps timeline: the frame-to-frame rotation; and, with ``--hands``, the depth of the instrument inside the
MANO hand meshes (winding-number volume test). Each later trajectory gets the mean per-frame difference to
the reference with a bootstrap 95% interval.

Use dense held-out masks. On 04_incision_suturing the eight reviewed rgb4k_3 masks said the silhouette refit
lowered IoU, while the 173 tracked masks showed a significant gain (IoU +0.023, contour -1.0 px, tip -3.7 px).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from .fit_tool_motion import NAME, reproject_tip
from .refine_tool_roll import cue_errors, manual_cues, ring_positions
from .session import Session
from .tool_silhouettes import MaskView, NeedleHolderGeometry, measure_pose, pose_at


# ---------------------------------------------------------------- hand volume
def cap_mesh(vertices, faces):
    """Close MANO's wrist opening with a fan around the boundary centroid: (vertices, faces) of a closed mesh."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    boundary = edges[counts[inverse.ravel()] == 1]
    center = len(vertices)
    cap = np.column_stack((boundary[:, 1], boundary[:, 0], np.full(len(boundary), center)))
    ring = np.unique(boundary)
    return np.vstack([vertices, vertices[ring].mean(axis=0)]), np.concatenate([faces, cap])


def winding(points, vertices, faces, chunk=512):
    """Generalised winding number of each point (1 inside a closed, consistently oriented mesh, 0 outside)."""
    triangles = vertices[faces]
    out = np.empty(len(points))
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk, None, :]
        a, b, c = (triangles[None, :, k] - p for k in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
        det = np.einsum("pfi,pfi->pf", a, np.cross(b, c))
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out[start:start + chunk] = np.arctan2(det, den).sum(-1) / (2 * np.pi)
    return out


def penetration_depth(points, vertices, faces):
    """Depth (m) of each point inside the closed hand mesh, approximated by the nearest-vertex distance; 0 outside."""
    depth = np.zeros(len(points))
    low, high = vertices.min(0) - .002, vertices.max(0) + .002
    near = np.flatnonzero(((points >= low) & (points <= high)).all(1))
    if len(near):
        inside = near[np.abs(winding(points[near], vertices, faces)) > .5]
        if len(inside):
            depth[inside] = cKDTree(vertices).query(points[inside])[0]
    return depth


def tool_samples(model: NeedleHolderGeometry, spacing=.003, cap=60, seed=0):
    """Fixed interior samples of the convex pieces, in their geom frames: (local points, geom ids)."""
    rng = np.random.default_rng(seed)
    local, ids = [], []
    for gid, verts in enumerate(np.split(model.vertices, model.splits)):
        hull = ConvexHull(verts)
        n = int(np.clip(hull.volume / spacing ** 3, 2, cap))
        candidates = rng.uniform(verts.min(0), verts.max(0), size=(6 * n, 3))
        inside = (candidates @ hull.equations[:, :3].T + hull.equations[:, 3] <= 0).all(1)
        points = np.vstack([candidates[inside][:n], verts[hull.vertices]])
        local.append(points)
        ids.append(np.full(len(points), gid))
    return np.concatenate(local), np.concatenate(ids)


def world_samples(model, samples, pose):
    local, ids = samples
    model.world_vertices(pose)
    rotation = model.data.geom_xmat.reshape(-1, 3, 3)[ids]
    return np.einsum("nij,nj->ni", rotation, local) + model.data.geom_xpos[ids]


# ---------------------------------------------------------------- per-frame metrics
def rotation_steps(poses):
    return {i: float(np.degrees(np.linalg.norm((poses[i - 1].rotation.inv() * poses[i].rotation).as_rotvec())))
            for i in range(1, len(poses)) if poses[i] is not None and poses[i - 1] is not None}


def per_frame(track, frames, model, holdout, session, tips, cues, hands=None, samples=None, stride=3):
    poses = [pose_at(track["anchors"], i, track["max_gap_frames"]) for i in range(frames)]
    result = {"iou": {}, "contour_px": {}, "tip_px": {}, "ring_px": {}, "rotation_step_deg": rotation_steps(poses)}
    for i, view in holdout.items():
        if poses[i] is not None:
            measured = measure_pose(model, view, poses[i])
            result["iou"][i], result["contour_px"][i] = measured["iou"], measured["contour_px_at_focal_1000"]
    for check in tips:
        error = reproject_tip(session, model, track, check)
        if error is not None:
            result["tip_px"][check["index"]] = error["error_px_at_focal_1000"]
    for i, frame_cues in cues.items():
        if poses[i] is not None:
            model.world_vertices(poses[i])
            for cue in frame_cues:
                center, rim = cue_errors(cue, *ring_positions(model))
                result["ring_px"][i] = float((rim if center is None else center).min())
    if hands is not None:
        result["penetration_mm"] = {}
        for i in range(0, len(poses), stride):
            if poses[i] is None:
                continue
            points = world_samples(model, samples, poses[i])
            depth = np.zeros(len(points))
            for vertices, faces in hands["meshes"](i):
                depth = np.maximum(depth, penetration_depth(points, vertices, faces))
            result["penetration_mm"][i] = 1000 * float(depth.max())
    return result


def summarize(values):
    v = np.asarray(list(values.values()), float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def paired(reference, other, draws=4000, seed=0):
    common = sorted(set(reference) & set(other))
    if len(common) < 2:
        return {"n": len(common)}
    diff = np.array([other[i] - reference[i] for i in common])
    boots = np.random.default_rng(seed).choice(diff, size=(draws, len(diff))).mean(1)
    low, high = np.percentile(boots, [2.5, 97.5])
    return {"n": len(common), "mean_diff": float(diff.mean()), "ci95": [float(low), float(high)],
            "significant": bool(low > 0 or high < 0)}


# ---------------------------------------------------------------- inputs
def load_holdout(session, bundle, camera, masks_path):
    layout = json.loads((bundle / "seven-view-layout.json").read_text())
    crop = layout["cameras"][camera]
    with np.load(bundle / "seven-view-masks" / f"{camera}-hands.npz", allow_pickle=False) as file:
        hand_masks = {int(k): file[k].astype(bool) for k in file.files}
    views = {}
    with np.load(masks_path, allow_pickle=False) as file:
        for key in file.files:
            index, mask = int(key), file[key].astype(bool)
            if 40 <= mask.sum() <= mask.size * .065 and index in hand_masks:
                frame_crop = crop.get("frame_crops", {}).get(f"{index:04d}", crop)
                views[index] = MaskView(session.cameras[camera], frame_crop, mask, hand_masks[index])
    return layout, views


def load_hands(path, times):
    with np.load(path, allow_pickle=False) as file:
        if file["times"].shape != times.shape or not np.allclose(file["times"], times, atol=1e-6, rtol=0):
            raise ValueError("The hand trajectory must use the trajectories' frame times")
        vertices, faces = file["mano_vertices"].astype(float), file["mano_faces"]

    def meshes(i):
        return [cap_mesh(vertices[i, side], faces[side]) for side in range(2) if np.isfinite(vertices[i, side]).all()]

    return {"meshes": meshes}


def compare(session, bundle, trajectories, masks_path=None, hands_path=None, camera=None, stride=3):
    first = next(iter(trajectories.values()))
    camera = camera or first["holdout_cameras"][0]
    masks_path = masks_path or bundle / "seven-view-masks" / f"{camera}-needle_holder.npz"
    layout, holdout = load_holdout(session, bundle, camera, masks_path)
    tips_path, marks_path = bundle / "seven-view-holdout-tips.json", bundle / "seven-view-ring-marks.json"
    tips = [t for t in json.loads(tips_path.read_text()) if t["camera"] == camera] if tips_path.exists() else []
    marks = [m for m in json.loads(marks_path.read_text()) if m["camera"] == camera] if marks_path.exists() else []
    cues = {i: c for i, c in manual_cues(session, layout, marks).items() if c}
    count = first["frames"]
    if any(t["frames"] != count for t in trajectories.values()) or len(layout["times"]) != count:
        raise ValueError("Trajectories and layout must share one frame timeline")
    model = NeedleHolderGeometry()
    hands = load_hands(hands_path, np.asarray(layout["times"])) if hands_path else None
    samples = tool_samples(model) if hands else None
    frames = {name: per_frame(t["tools"][NAME], count, model, holdout, session, tips, cues, hands, samples, stride)
              for name, t in trajectories.items()}
    reference = next(iter(frames))
    report = {"holdout_camera": camera, "holdout_masks": str(masks_path), "reference": reference, "methods": {}}
    for name, values in frames.items():
        entry = {metric: summarize(per) for metric, per in values.items()}
        if name != reference:
            entry["paired_vs_reference"] = {metric: paired(frames[reference][metric], per)
                                            for metric, per in values.items()}
        report["methods"][name] = entry
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("session", type=Path)
    parser.add_argument("bundle", type=Path, help="tool-fit bundle with the layout, hand masks, tips and ring marks")
    parser.add_argument("trajectories", type=Path, nargs="+", help="the first one is the reference")
    parser.add_argument("--holdout-masks", type=Path, help="instrument masks of the held-out camera (frame-keyed npz)")
    parser.add_argument("--camera", help="held-out camera (default: the reference's holdout_cameras)")
    parser.add_argument("--hands", type=Path, help="MANO trajectory npz for the hand-penetration depth")
    parser.add_argument("--penetration-stride", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.penetration_stride < 1:
        parser.error("--penetration-stride must be positive")
    trajectories = {str(path): json.loads(path.read_text()) for path in args.trajectories}
    report = compare(Session(args.session), args.bundle, trajectories, args.holdout_masks, args.hands,
                     args.camera, args.penetration_stride)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
    for name, entry in report["methods"].items():
        line = f"{Path(name).name:48s}"
        for metric in ("iou", "contour_px", "tip_px", "ring_px", "rotation_step_deg", "penetration_mm"):
            if metric in entry and entry[metric].get("n"):
                line += f" {metric} {entry[metric]['mean']:.3f}"
                pair = entry.get("paired_vs_reference", {}).get(metric, {})
                if "mean_diff" in pair:
                    line += f" ({pair['mean_diff']:+.3f}{'*' if pair['significant'] else ''})"
        print(line)


if __name__ == "__main__":
    main()
