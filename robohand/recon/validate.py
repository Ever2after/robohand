"""Independent check of RGB-triangulated hand keypoints against RealSense depth.

The keypoints come from colour images only, so depth is a measurement they never saw. Two tests,
on keypoints that move slowly (< ``max_speed``; depth frames are matched by nearest time):

* **Surface distance.** The depth of all RealSense cameras around the hands is fused into one
  point cloud in the board frame, and each keypoint's distance to the nearest surface point is
  measured. Keypoints sit inside the hand: fingertips 0-5 mm from the skin, finger joints about a
  finger radius (6-10 mm), knuckles and wrist deeper (10-25 mm). A keypoint well outside the
  hand reads far from every surface.
* **Free space.** If a camera sees a surface clearly *behind* a keypoint along its ray (by more
  than ``free_space``), that camera looks through the keypoint's position, so the keypoint
  is in empty space. That is an error, unless the depth missed a thin finger.

The keypoint distance cannot rank methods for interior keypoints: a keypoint pulled toward the skin reads
closer. On 04_incision_suturing RTMW middle joints read 3.8 mm against 6.2 mm for WiLoR, yet 7.6% of them
were in free space (WiLoR 1.6%) and a MANO fit to them matched the depth surface worse. The wrist's
15-20 mm is anatomical: the MANO wrist joint lies 18 mm under its own surface.

For results with MANO meshes, ``check_mesh`` measures the depth surface against the mesh surface instead:
each depth point's distance to the nearest mesh triangle, per region of the nearest joint, on points within
30 mm of every compared mesh, and the share of mesh vertices in free space. With ``hand_masks`` (the SAM
hand masks of a tool-fit bundle) the depth cloud is limited to hand pixels, so the instrument and pad do
not count as hand. It resolves rigid errors of about 4 mm (a random 2 mm shift per frame barely registers).

    python -m robohand.recon.validate <session folder> [--result hands3d.npz]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from robohand.recon.hands3d import HANDS
from robohand.recon.session import Session

GROUPS = {"wrist": [0], "knuckles": [1, 5, 9, 13, 17], "middle joints": [2, 3, 6, 7, 10, 11, 14, 15, 18, 19],
          "fingertips": [4, 8, 12, 16, 20]}


def depth_frames(session: Session, name: str, wanted):
    import av

    path = session.folder / f"{name}_depth_raw.mkv"
    scale = session.info["devices"][name]["depth_scale_m"]
    wanted = set(int(i) for i in wanted)
    last = max(wanted)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for index, frame in enumerate(container.decode(stream)):
            if index > last:
                break
            if index in wanted:
                depth = frame.to_ndarray().astype(np.float32)
                depth[(depth == 0) | (depth == 65535)] = np.nan
                yield index, depth * scale


def hand_cloud(camera, depth, joints, margin_px=40, stride=2, max_range=0.08):
    """Depth pixels around the hands, back-projected to the board frame; only points within
    ``max_range`` of a keypoint, so the table and the other objects do not count as hand."""
    pts = joints.reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) == 0:
        return np.zeros((0, 3), np.float32)
    uv = camera.project(pts)
    x0, y0 = np.maximum(uv.min(0) - margin_px, 0).astype(int)
    x1, y1 = np.minimum(uv.max(0) + margin_px, [camera.width - 1, camera.height - 1]).astype(int)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 3), np.float32)
    vs, us = np.mgrid[y0:y1:stride, x0:x1:stride]
    Xb = backproject(camera, depth, us, vs, np.ones(us.shape, bool))
    near = cKDTree(pts).query(Xb, distance_upper_bound=max_range)[0] < max_range
    return Xb[near]


def backproject(camera, depth, us, vs, keep):
    """Board-frame points (float32) of the depth pixels (us, vs) where ``keep`` and the depth is valid."""
    z = depth[vs, us]
    keep = keep & np.isfinite(z)
    ray = camera.normalize(np.stack([us[keep], vs[keep]], -1).astype(float))
    camera_points = np.concatenate([ray * z[keep, None], z[keep, None]], 1)
    return ((camera_points - camera.t) @ camera.R).astype(np.float32)


def check_many(session: Session, tracks, every=4, max_speed=0.10, free_space=0.015, *, selection=None):
    """Decode each depth frame once, using the first track's time offsets for all results."""
    reference = tracks[0]
    times = reference["times"]
    joints = np.stack([track["joints"] for track in tracks], axis=1)
    valid = np.stack([track["valid"] for track in tracks], axis=1)
    if selection is None:
        speed = np.linalg.norm(np.gradient(joints, times, axis=0), axis=-1)
        use = valid & (speed < max_speed)
    else:
        use = valid & selection[:, None]
    cloud_joints = np.where(valid[..., None], joints, np.nan)
    offsets = dict(zip(reference["cameras"], reference["offsets"]))
    ks = np.arange(0, len(times), every)
    clouds = {k: [] for k in ks}
    shape = (len(ks), *valid.shape[1:])
    violations = np.zeros(shape, bool)
    seen_at_depth = np.zeros(shape, bool)
    cameras = []
    for name, camera in session.cameras.items():
        if camera.kind != "realsense" or not (session.folder / f"{name}_depth_raw.mkv").exists():
            continue
        cameras.append(name)
        camera.offset = float(offsets.get(name, 0.0))
        by_frame = {}
        for sample, pos in enumerate(camera.frames_at(times[ks])):
            by_frame.setdefault(int(camera.frames[pos]), []).append(sample)
        for index, depth in depth_frames(session, name, by_frame):
            for sample in by_frame[index]:
                k = ks[sample]
                clouds[k].append(hand_cloud(camera, depth, cloud_joints[k]))
                ok = use[k]
                if not ok.any():
                    continue
                points = joints[k][ok]
                z = camera.to_camera(points)[:, 2]
                uv = np.round(camera.project(points)).astype(int)
                height, width = depth.shape
                inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
                surface = np.full(len(z), np.nan)
                surface[inside] = depth[uv[inside, 1], uv[inside, 0]]
                seen = np.isfinite(surface)
                seen_at_depth[sample][ok] |= seen
                violations[sample][ok] |= seen & (surface - z > free_space)

    distance = np.full(shape, np.nan)
    for sample, k in enumerate(ks):
        cloud = np.concatenate(clouds[k]) if clouds[k] else np.zeros((0, 3))
        if len(cloud) < 50:
            seen_at_depth[sample] = False
            violations[sample] = False
            continue
        ok = use[k]
        if ok.any():
            distance[sample][ok] = cKDTree(cloud).query(joints[k][ok])[0]
    return [
        {"distance": distance[:, method], "free": violations[:, method],
         "seen": seen_at_depth[:, method], "cameras": cameras}
        for method in range(len(tracks))
    ]


def check(session: Session, result: dict, every: int = 4, max_speed: float = 0.10, free_space: float = 0.015):
    return check_many(session, [result], every, max_speed, free_space)[0]


def load_hand_masks(bundle: Path):
    """SAM hand masks of the RealSense cameras in a tool-fit bundle, dilated by 3 px:
    {camera: (crop origin, crop scale, {frame index: mask})}."""
    import cv2

    layout = json.loads((bundle / "seven-view-layout.json").read_text())
    masks = {}
    for name, crop in layout["cameras"].items():
        path = bundle / "seven-view-masks" / f"{name}-hands.npz"
        if not name.startswith("d4") or not path.exists():
            continue
        with np.load(path, allow_pickle=False) as file:
            frames = {int(k): cv2.dilate(file[k].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                      for k in file.files}
        masks[name] = (np.asarray(crop["origin"], float), np.asarray(crop["scale"], float), frames)
    return masks


def masked_cloud(camera, depth, mask, origin, scale, stride=2):
    """Depth pixels inside a crop-space hand mask, back-projected to the board frame."""
    vs, us = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    cu = np.round((us - origin[0]) * scale[0]).astype(int)
    cv = np.round((vs - origin[1]) * scale[1]).astype(int)
    inside = (cu >= 0) & (cu < mask.shape[1]) & (cv >= 0) & (cv < mask.shape[0])
    keep = np.zeros_like(inside)
    keep[inside] = mask[cv[inside], cu[inside]]
    return backproject(camera, depth, us, vs, keep)


def check_mesh(session: Session, tracks: dict, every=4, hand_masks=None, near=0.03, free_space=0.015):
    """Depth surface against MANO mesh surfaces for tracks with ``mano_vertices`` (see the module notes).
    All tracks must share one timeline; depth timing follows the first. With ``hand_masks`` every
    ``every // 2``-th frame that has masks in all cameras is used, otherwise every ``every``-th frame."""
    import trimesh

    names = list(tracks)
    reference = tracks[names[0]]
    times = reference["times"]
    if hand_masks:
        common = set.intersection(*(set(frames) for _, _, frames in hand_masks.values()))
        ks = np.array(sorted(common))[::max(1, every // 2)]
    else:
        ks = np.arange(0, len(times), every)
    joints = np.concatenate([np.where(t["valid"][..., None], t["joints"], np.nan) for t in tracks.values()], axis=1)
    offsets = dict(zip(reference["cameras"], reference["offsets"]))
    clouds = {k: [] for k in ks}
    depths = {k: [] for k in ks}
    cameras = []
    for name, camera in session.cameras.items():
        if camera.kind != "realsense" or not (session.folder / f"{name}_depth_raw.mkv").exists():
            continue
        if hand_masks is not None and name not in hand_masks:
            continue
        cameras.append(name)
        camera.offset = float(offsets.get(name, 0.0))
        by_frame = {}
        for sample, position in enumerate(camera.frames_at(times[ks])):
            by_frame.setdefault(int(camera.frames[position]), []).append(sample)
        for index, depth in depth_frames(session, name, by_frame):
            for sample in by_frame[index]:
                k = ks[sample]
                if hand_masks is None:
                    clouds[k].append(hand_cloud(camera, depth, joints[k]))
                else:
                    origin, scale, frames = hand_masks[name]
                    points = masked_cloud(camera, depth, frames[k], origin, scale)
                    known = joints[k][np.isfinite(joints[k]).all(-1)]
                    if len(points) and len(known):
                        points = points[cKDTree(known).query(points, distance_upper_bound=0.08)[0] < 0.08]
                    clouds[k].append(points)
                depths[k].append((camera, depth))

    distances = {n: {group: [] for group in GROUPS} for n in names}
    free = {n: [0, 0] for n in names}
    wrist_depth = {n: [] for n in names}
    for k in ks:
        cloud = np.concatenate(clouds[k]) if clouds[k] else np.zeros((0, 3))
        if len(cloud) < 50:
            continue
        for side in range(2):
            vertices = [tracks[n]["mano_vertices"][k, side] for n in names]
            if not all(np.isfinite(v).all() for v in vertices):
                continue
            keep = np.ones(len(cloud), bool)
            for n, v in zip(names, vertices):
                other = tracks[n]["mano_vertices"][k, 1 - side]
                d_this = cKDTree(v).query(cloud)[0]
                d_other = cKDTree(other).query(cloud)[0] if np.isfinite(other).all() else np.inf
                keep &= (d_this < near) & (d_this <= d_other)
            points = cloud[keep]
            if len(points) < 20:
                continue
            for n, v in zip(names, vertices):
                mesh = trimesh.Trimesh(v, tracks[n]["mano_faces"][side], process=False)
                distance = trimesh.proximity.closest_point(mesh, points)[1]
                region = cKDTree(tracks[n]["joints"][k, side]).query(points)[1]
                for group, members in GROUPS.items():
                    distances[n][group].append(distance[np.isin(region, members)])
                for camera, depth in depths[k]:
                    z = camera.to_camera(v)[:, 2]
                    uv = np.round(camera.project(v)).astype(int)
                    ok = (uv[:, 0] >= 0) & (uv[:, 0] < depth.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < depth.shape[0])
                    surface = np.full(len(v), np.nan)
                    surface[ok] = depth[uv[ok, 1], uv[ok, 0]]
                    seen = np.isfinite(surface)
                    free[n][0] += int((seen & (surface - z > free_space)).sum())
                    free[n][1] += int(seen.sum())
                wrist_depth[n].append(float(mesh.nearest.on_surface(tracks[n]["joints"][k, side, :1])[1][0]))

    def stats(values):
        values = np.concatenate(values) * 1000 if values else np.zeros(0)
        if not len(values):
            return {"n": 0}
        return {"n": int(len(values)), "median_mm": float(np.median(values)), "p90_mm": float(np.percentile(values, 90)),
                "within_5mm_pct": float(100 * (values < 5).mean())}

    return {
        "cameras": cameras, "frames": len(ks), "hand_masks": hand_masks is not None,
        "methods": {n: {"surface": {**{g: stats(distances[n][g]) for g in GROUPS},
                                    "all": stats([d for g in GROUPS for d in distances[n][g]])},
                        "vertex_free_space_pct": float(100 * free[n][0] / max(1, free[n][1])),
                        "wrist_joint_depth_mm": float(1000 * np.median(wrist_depth[n])) if wrist_depth[n] else None}
                    for n in names},
    }


def summarize(report, label=""):
    d, free, seen = report["distance"], report["free"], report["seen"]
    print(f"\n{label} depth check with {', '.join(report['cameras'])} (keypoints moving < 0.1 m/s)")
    print(f"{'':6s}{'':15s}{'n':>6s}  {'surface distance mm: median':>28s}  {'p90':>5s}  {'>20mm':>6s}  {'in free space':>13s}")
    for h, hand in enumerate(HANDS):
        for group, members in GROUPS.items():
            values = d[:, h][:, members] * 1000
            ok = np.isfinite(values)
            if ok.sum() < 20:
                continue
            v = values[ok]
            f = free[:, h][:, members][seen[:, h][:, members]]
            print(f"{hand:6s}{group:15s}{ok.sum():6d}  {np.median(v):28.1f}  {np.percentile(v, 90):5.1f}  "
                  f"{100 * (v > 20).mean():5.0f}%  {100 * f.mean():12.0f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("session")
    parser.add_argument("--result", nargs="+", default=["hands3d.npz"])
    parser.add_argument("--fitted", action="store_true", help="also check the skeleton fit")
    parser.add_argument("--hand-masks", type=Path, help="tool-fit bundle whose SAM hand masks limit the mesh check's depth")
    args = parser.parse_args()
    session = Session(args.session)
    masks = load_hand_masks(args.hand_masks) if args.hand_masks else None
    for name in args.result:
        result = dict(np.load(session.recon / name))
        summarize(check(session, result), name)
        if "mano_vertices" in result:
            mesh = check_mesh(session, {name: result}, hand_masks=masks)["methods"][name]
            print(f"{name} MANO surface vs depth ({'hand masks' if masks else 'near keypoints'}): "
                  + ", ".join(f"{g} {s['median_mm']:.1f} mm" for g, s in mesh["surface"].items() if s["n"])
                  + f"; vertices in free space {mesh['vertex_free_space_pct']:.2f}%")
        if args.fitted and "fitted" in result:
            result["joints"] = np.where(np.isfinite(result["fitted"]), result["fitted"], result["joints"])
            result["valid"] = result["valid"] & np.isfinite(result["fitted"]).all(-1)
            summarize(check(session, result), name + " (skeleton fit)")


if __name__ == "__main__":
    main()
