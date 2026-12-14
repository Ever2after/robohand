"""Dataset and fitting-quality figures for the takes of a task, for paper and poster tables.

There is no ground truth. Each figure is a consistency check of the fit with its own evidence, a measurement the
fit never used (a camera left out of the fusion, RealSense depth), or a physical-plausibility check.

    python -m robohand.recon.metrics take <session> <work dir> --out take.json \\
        [--heldout <camera>=<tracks fused without it> ...] [--hand-depth <compare.json>] \\
        [--reference <tracks.json> --reference-range 19 28]
    python -m robohand.recon.metrics table take.json [...]        # markdown tables, pooled over the takes

Data
    duration; cameras (resolution, frame rate, frames, depth); calibration error on held-out board views (px)
Instruments, on the samples of the automatic pipeline (``tracks.json``, every 4th frame = 7.5 Hz)
    coverage          samples with a pose / samples
    views             cameras that agree with the pose (the fusion's consensus), mean over posed samples
    in-view IoU       projected model against the instrument's mask in every camera that has one (hand pixels
                      and skin-coloured pixels left out, as in the fit); with the contour distance (mean of both
                      directions) at the instrument's distance from the camera (mm)
    held-out IoU      the same in a camera left out of the fusion (``--heldout``, fusion A on the raw masks of
                      the other cameras), against that camera's SAM mask as named by the identity check (which
                      uses the other cameras' fused pose); paired with the IoU of the fusion that used the camera
    spikes            posed samples > 3 cm or 30 deg off the interpolation of their neighbours (<= 2 samples away)
    rotation jumps    frames of the 30 Hz replay track turning > 10 deg from the previous frame
    jitter            95th percentile of the tip's second difference in the replay track (mm/frame^2)
    floating          posed samples outside the work volume, or neither near a hand mesh nor on the table
    two in one place  samples where the backs and tips of two instruments both lie within 2 cm
    hand penetration  deepest instrument vertex inside a MANO hand mesh (signed distance to the nearest
                      triangle) on posed samples within 1 cm of a hand mesh
    reference         tip distance and needle-holder roll against a track checked by eye, over a time range
Hands (MANO, 30 Hz)
    coverage; cameras per joint; ray residual of the triangulation; MANO joints against the triangulated joints;
    jitter (as for the instruments, on all joints); from ``compare`` (depth the fit never used): mesh-to-depth
    surface distance and mesh vertices in free space
Pad
    size, posed samples, motion over the take
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from . import instrument_fusion as fusion
from .instrument_catalog import INSTRUMENTS
from .instrument_common import camera_ray, reference_points, supported
from .session import Session
from .tool_silhouettes import Pose, instrument_geometry, interpolate

NEIGHBOURS = 8              # frames: a spike needs both neighbours within two samples
SPIKE_M, SPIKE_DEG = .03, 30.
ROTATION_JUMP_DEG = 10.
CLASH_M = .02
CONTACT_M = .01
PENETRATION_MM = 5.
WORKERS = 64


# ---------------------------------------------------------------- data
def data_summary(session_dir, work):
    session = json.loads((session_dir / "session.json").read_text())
    calibration = json.loads((session_dir / "calibration.json").read_text())
    samples = json.loads((work / "samples.json").read_text())
    cameras = {}
    for name, d in session["devices"].items():
        cameras[name] = dict(model=d["name"], resolution=d["resolution"], depth=d["depth_sensor_resolution"],
                             fps=d["target_fps"], frames=session["tracks"][f"{name}_color"]["frames"])
    for name, d in session.get("webcams", {}).get("cameras", {}).items():
        cameras[name] = dict(model=d["device"]["name"], resolution=d["device"]["resolution"], depth=None,
                             fps=round(d["mean_fps"], 2), frames=d["frames"])
    for name, c in cameras.items():
        error = calibration["cameras"].get(name, {}).get("heldout_error_px")
        c.update(tracked=name in samples["cameras"], calibration_px=error and round(error["median"], 3))
    streams = list(session["tracks"].values()) + list(session.get("webcams", {}).get("cameras", {}).values())
    return dict(duration_s=round(session["duration_s"], 2), samples=len(samples["indices"]),
                hand_frames=len(samples["times"]), cameras=cameras,
                colour_frames=sum(t["frames"] for k, t in session["tracks"].items() if k.endswith("_color"))
                + sum(c["frames"] for c in session.get("webcams", {}).get("cameras", {}).values()),
                depth_frames=sum(t["frames"] for k, t in session["tracks"].items() if k.endswith("_depth")),
                gigabytes=round(sum(t["bytes"] for t in streams) / 1e9, 2))


# ---------------------------------------------------------------- instruments
def posed(track):
    return sorted((r for r in track["anchors"] if r.get("source", "silhouette") == "silhouette"), key=lambda r: r["index"])


def rotation(row):
    return Rotation.from_quat(row["quaternion_wxyz"], scalar_first=True)


def roll_between(a, b):
    """Rotation about the instrument (x) axis left after aligning a's axis with b's (deg)."""
    m = (a.inv() * b).as_matrix()
    return abs(np.degrees(np.arctan2(m[2, 1] - m[1, 2], m[1, 1] + m[2, 2])))


def spikes(rows):
    count = 0
    for a, b, c in zip(rows, rows[1:], rows[2:]):
        if b["index"] - a["index"] > NEIGHBOURS or c["index"] - b["index"] > NEIGHBOURS:
            continue
        s = (b["index"] - a["index"]) / (c["index"] - a["index"])
        moved = max(np.linalg.norm(np.subtract(b[key], (1 - s) * np.asarray(a[key]) + s * np.asarray(c[key])))
                    for key in ("position_m", "tip_m"))
        middle = Slerp([0, 1], Rotation.concatenate([rotation(a), rotation(c)]))([s])[0]
        if moved > SPIKE_M or np.degrees((middle.inv() * rotation(b)).magnitude()) > SPIKE_DEG:
            count += 1
    return count


def second_differences(points):
    """|x[i-1] - 2 x[i] + x[i+1]| in mm over consecutive frames; ``points`` maps frame -> (..., 3) in metres."""
    out = []
    for i in points:
        if i - 1 in points and i + 1 in points:
            d = 1000 * np.linalg.norm(points[i - 1] - 2 * points[i] + points[i + 1], axis=-1)
            out.extend(np.ravel(d)[np.isfinite(np.ravel(d))])
    return out


def replay_motion(track):
    rows = {r["index"]: r for r in track["anchors"] if r.get("source") != "static_park"}
    turns = [np.degrees((rotation(rows[i]).inv() * rotation(rows[i + 1])).magnitude()) for i in rows if i + 1 in rows]
    jitter = second_differences({i: np.asarray(r["tip_m"]) for i, r in rows.items()})
    return dict(replay_steps=len(turns), rotation_jumps=int(np.sum(np.asarray(turns) > ROTATION_JUMP_DEG)),
                jitter_p95_mm=float(np.percentile(jitter, 95)) if jitter else None)


def oriented_meshes(hands, index):
    import trimesh
    meshes = []
    for side in range(2):
        v = hands.vertices[index, side]
        if np.isfinite(v).all():
            mesh = trimesh.Trimesh(v, hands.faces[side], process=False)
            meshes.append((cKDTree(v), mesh, 1. if mesh.volume >= 0 else -1.))   # faces outward when positive
    return meshes


def penetration_mm(meshes, vertices):
    """None when no hand mesh comes within CONTACT_M, else the deepest vertex inside one (0 if none is inside)."""
    import trimesh
    deepest, contact = 0., False
    for tree, mesh, sign in meshes:
        gap, _ = tree.query(vertices)
        if gap.min() > CONTACT_M:
            continue
        contact = True
        near = vertices[gap < .03]
        closest, distance, triangle = trimesh.proximity.closest_point(mesh, near)
        inside = sign * ((near - closest) * mesh.face_normals[triangle]).sum(1) < 0
        if inside.any():
            deepest = max(deepest, 1000 * float(distance[inside].max()))
    return deepest if contact else None


def check_pose(task):
    """Silhouette agreement and plausibility of one posed sample: (name, k, [(camera, IoU, contour mm)], floating,
    lowest point (m), penetration (mm) or None)."""
    name, k, row, only, plausibility = task
    pose = Pose.from_anchor(row)
    model = fusion.model_of(name)
    vertices = model.world_vertices(pose)
    centre = vertices.mean(0)
    views = []
    for c, view in fusion.views_of(name, k)[0]:
        if only is None or c == only:
            iou, contour = view.measure(view.render(model, vertices))
            views.append((c, iou, contour * float(np.linalg.norm(centre - view.camera.center))))   # mrad * m = mm
    if not plausibility:
        return name, k, views, None, None, None
    hands = fusion.CTX["hands"]
    index = row["index"]
    return (name, k, views, not supported(model, hands, pose, index), float(vertices[:, 2].min()),
            penetration_mm(oriented_meshes(hands, index), vertices))


def sample_of(row):
    k = int(np.searchsorted(fusion.CTX["indices"], row["index"]))
    if fusion.CTX["indices"][k] != row["index"]:
        raise ValueError(f"anchor {row['index']} is not a sample")
    return k


def checked(tasks, workers):
    with get_context("fork").Pool(workers) as pool:
        return pool.map(check_pose, tasks, chunksize=4)


def instrument_metrics(session_dir, work, hands_path, workers=WORKERS):
    tracks = json.loads((work / "tracks.json").read_text())
    replay = json.loads((work / "tracks-smoothed.json").read_text())
    n = len(json.loads((work / "samples.json").read_text())["indices"])
    fusion.setup(session_dir, work, hands_path, "masks-repaired")
    tasks = [(x, sample_of(r), r, None, True) for x in tracks["tools"] for r in posed(tracks["tools"][x])]
    results = checked(tasks, workers)
    out = {}
    for x, track in tracks["tools"].items():
        rows = posed(track)
        mine = [r for r in results if r[0] == x]
        views = [v for r in mine for v in r[2]]
        contacts = [r[5] for r in mine if r[5] is not None]
        out[x] = dict(
            samples=n, posed=len(rows), views=float(np.mean([len(r["cameras"]) for r in rows])) if rows else 0.,
            in_view_iou=[round(v[1], 4) for v in views], in_view_contour_mm=[round(v[2], 3) for v in views],
            spikes=spikes(rows), **replay_motion(replay["tools"][x]),
            floating=int(sum(r[3] for r in mine)), below_table_5mm=int(sum(r[4] < -.005 for r in mine)),
            contact_samples=len(contacts), penetration_mm=[round(p, 2) for p in contacts])
    ends = {x: {r["index"]: (np.asarray(r["position_m"]), np.asarray(r["tip_m"])) for r in posed(t)}
            for x, t in tracks["tools"].items()}
    names = list(ends)
    clash = sum(np.linalg.norm(ends[a][i][0] - ends[b][i][0]) < CLASH_M and np.linalg.norm(ends[a][i][1] - ends[b][i][1]) < CLASH_M
                for ai, a in enumerate(names) for b in names[ai + 1:] for i in set(ends[a]) & set(ends[b]))
    return out, int(clash)


def heldout_metrics(session_dir, work, hands_path, heldout, workers=WORKERS):
    """{camera: {instrument: {held-out IoU, IoU of the fusion that used the camera, on the same samples}}}"""
    full = json.loads((work / "tracks-a.json").read_text())
    out = {}
    for camera, path in heldout.items():
        loo = json.loads(Path(path).read_text())
        fusion.setup(session_dir, work, hands_path, "masks-fused")
        fusion.CTX["masks"] = {camera: fusion.CTX["masks"][camera]}        # only the left-out camera's views
        pairs = []
        for x in loo["tools"]:
            used = {r["index"]: r for r in posed(full["tools"][x])}
            for r in posed(loo["tools"][x]):
                if r["index"] in used:
                    pairs += [(x, sample_of(r), r, camera, False), (x, sample_of(r), used[r["index"]], camera, False)]
        results = checked(pairs, workers)
        out[camera] = {}
        for x in loo["tools"]:
            got = [(a[2][0], b[2][0]) for a, b in zip(results[::2], results[1::2]) if a[0] == x and a[2] and b[2]]
            out[camera][x] = dict(heldout_iou=[round(a[1], 4) for a, _ in got], used_iou=[round(b[1], 4) for _, b in got],
                                  heldout_contour_mm=[round(a[2], 3) for a, _ in got],
                                  used_contour_mm=[round(b[2], 3) for _, b in got])
    return out


def reference_metrics(tracks, reference, time_range):
    t0, t1 = tracks["time_s"]
    dt = (t1 - t0) / (tracks["frames"] - 1)
    out = {}
    for x in tracks["tools"]:
        if x not in reference["tools"]:
            continue
        ours, theirs = ({r["index"]: r for r in posed(t["tools"][x])} for t in (tracks, reference))
        common = [i for i in ours if i in theirs and time_range[0] <= t0 + i * dt <= time_range[1]]
        tip = [1000 * np.linalg.norm(np.subtract(ours[i]["tip_m"], theirs[i]["tip_m"])) for i in common]
        roll = [roll_between(rotation(theirs[i]), rotation(ours[i])) for i in common]
        out[x] = dict(samples=len(common), tip_mm=[round(v, 2) for v in tip], roll_deg=[round(v, 2) for v in roll])
    return out


# ---------------------------------------------------------------- hand-clicked references
def pose_at_frame(track, frame, max_gap):
    """The track's pose at a fractional hand-timeline frame, interpolated between anchors at most ``max_gap``
    frames apart, or None."""
    rows = sorted((r for r in track["anchors"] if r.get("source") != "static_park"), key=lambda r: r["index"])
    indices = np.array([r["index"] for r in rows])
    j = int(np.searchsorted(indices, frame))
    if j < len(rows) and indices[j] == frame:
        return Pose.from_anchor(rows[j])
    if j == 0 or j == len(rows) or indices[j] - indices[j - 1] > max_gap:
        return None
    a, b = rows[j - 1], rows[j]
    return interpolate(Pose.from_anchor(a), Pose.from_anchor(b), (frame - a["index"]) / (b["index"] - a["index"]))


def ends_of(name, pose):
    """(back, tip) in the board frame: the points the clicks name (``instrument_common.reference_points``)."""
    model = instrument_geometry(name, INSTRUMENTS[name].length_m)
    back, tip = reference_points(name, model, INSTRUMENTS[name].length_m)
    return pose.position + pose.rotation.apply(back), pose.position + pose.rotation.apply(tip)


def frame_of(tracks, time_s):
    t0, t1 = tracks["time_s"]
    return (time_s - t0) / ((t1 - t0) / (tracks["frames"] - 1))


def end_marks_metrics(session_dir, work, marks_path):
    """Instrument ends clicked in two or more cameras (``anchor-marks.json``: per time, per instrument, per camera
    {"tip": [u, v], "back": [u, v]}), triangulated, against the replay track at that time. The clicks are on the
    frames the hand timeline picks for the time, so they share the replay's timeline."""
    session = Session(session_dir)
    replay = json.loads((work / "tracks-smoothed.json").read_text())
    out = []
    for entry in json.loads(Path(marks_path).read_text()):
        for name, cameras in entry["tools"].items():
            pose = pose_at_frame(replay["tools"][name], frame_of(replay, entry["time_s"]), 8)
            if pose is None:
                continue
            for end, ours in zip(("back", "tip"), ends_of(name, pose)):
                rays = [camera_ray(session.cameras[c], marks[end]) for c, marks in cameras.items() if end in marks]
                if len(rays) < 2:
                    continue
                point, spread = closest_point(rays)
                out.append(dict(time_s=entry["time_s"], instrument=name, end=end, cameras=len(rays),
                                error_mm=round(1000 * float(np.linalg.norm(ours - point)), 2),
                                click_spread_mm=round(1000 * spread, 2)))
    return out


def closest_point(rays):
    """Least-squares point nearest to the rays, and its mean distance from them (m)."""
    a, b = np.zeros((3, 3)), np.zeros(3)
    for centre, direction in rays:
        m = np.eye(3) - np.outer(direction, direction)
        a, b = a + m, b + m @ centre
    point = np.linalg.solve(a, b)
    gaps = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (point - c)) for c, d in rays]
    return point, float(np.mean(gaps))


def tip_marks_metrics(session_dir, work, marks_path, marks_offsets, tracks):
    """Needle-holder tips clicked in one camera's native frames (``seven-view-holdout-tips.json``: camera, time_s,
    tip_native_px), against each track in ``tracks`` ({label: tracks dict}) projected into that camera: pixel error
    and the same at the tip's depth (mm). ``marks_offsets`` are the camera offsets of the timeline the clicks were
    made on; the time is moved onto this take's timeline so both name the same camera frame."""
    session = Session(session_dir)
    ours = json.loads((work / "samples.json").read_text())["camera_offsets"]
    out = {label: [] for label in tracks}
    for mark in json.loads(Path(marks_path).read_text()):
        camera = session.cameras[mark["camera"]]
        time_s = mark["time_s"] + marks_offsets[mark["camera"]] - ours[mark["camera"]]
        for label, track in tracks.items():
            pose = pose_at_frame(track["tools"]["needle_holder"], frame_of(track, time_s), 8)
            if pose is None:
                continue
            back, tip = ends_of("needle_holder", pose)
            a, b = camera.project(back), camera.project(tip)
            axis = (b - a) / np.linalg.norm(b - a)
            error = np.asarray(mark["tip_native_px"]) - b                  # click minus ours, + along = beyond our tip
            mm = camera.to_camera(tip)[2] / camera.focal * 1000            # per pixel at the tip's depth
            out[label].append(dict(time_s=round(mark["time_s"], 3), error_px=round(float(np.linalg.norm(error)), 2),
                                   error_mm=round(float(np.linalg.norm(error)) * mm, 2),
                                   along_mm=round(float(error @ axis) * mm, 2),
                                   across_mm=round(float(error @ [-axis[1], axis[0]]) * mm, 2)))
    return out


# ---------------------------------------------------------------- hands and pad
def hand_metrics(hands_path, depth_report=None):
    z = np.load(hands_path)
    meshes = np.isfinite(z["mano_vertices"]).all(axis=(2, 3))
    valid = z["valid"].astype(bool)
    joints = z["joints"]
    moved = 1000 * np.linalg.norm(joints - z["triangulated_joints"], axis=-1)
    jitter = second_differences({i: joints[i] for i in range(len(joints)) if meshes[i].all()})
    out = dict(frames=int(len(joints)), both_hands=float(meshes.all(1).mean()), left=float(meshes[:, 0].mean()),
               right=float(meshes[:, 1].mean()), views_per_joint=float(z["views"][valid].mean()),
               ray_residual_mm=float(1000 * np.median(z["error"][valid])),
               mano_to_triangulated_mm=float(np.median(moved[valid & np.isfinite(moved)])),
               jitter_p95_mm=float(np.percentile(jitter, 95)))
    if depth_report:
        report = json.loads(Path(depth_report).read_text())
        out["depth"] = report
    return out


def pad_metrics(work):
    pad = json.loads((work / "pad.json").read_text()) if (work / "pad.json").exists() else None
    if not pad or pad.get("absent"):
        return {"absent": True}
    rows = pad["anchors"]
    xy = 1000 * np.asarray([r["center_m"] for r in rows])
    yaw = np.degrees(np.unwrap(2 * np.asarray([r["yaw_rad"] for r in rows])) / 2)
    return dict(size_mm=[round(1000 * s, 1) for s in pad["size_m"]], top_mm=round(1000 * pad["top_m"], 1),
                posed=len(rows), cameras=float(np.mean([r["cameras"] for r in rows])),
                moved_mm=[round(float(v), 1) for v in np.ptp(xy, axis=0)], turned_deg=round(float(np.ptp(yaw)), 1))


# ---------------------------------------------------------------- tables
def pooled(values, f=np.median):
    return float(f(values)) if len(values) else float("nan")


def table(takes):
    lines = ["## Data", "", "| take | duration (s) | colour frames (all cameras) | depth frames | GB | hand frames (30 Hz) | "
             "instrument samples (7.5 Hz) | cameras tracked |", "|---|---|---|---|---|---|---|---|"]
    for name, t in takes.items():
        d = t["data"]
        lines.append(f"| {name} | {d['duration_s']:.1f} | {d['colour_frames']} | {d['depth_frames']} | {d['gigabytes']:.1f} | "
                     f"{d['hand_frames']} | {d['samples']} | {sum(c['tracked'] for c in d['cameras'].values())} of {len(d['cameras'])} |")
    total = lambda key: sum(t["data"][key] for t in takes.values())
    lines += [f"| total | {total('duration_s'):.1f} | {total('colour_frames')} | {total('depth_frames')} | {total('gigabytes'):.1f} | "
              f"{total('hand_frames')} | {total('samples')} | |", ""]
    first = next(iter(takes.values()))["data"]["cameras"]
    lines += ["| camera | model | colour | depth | fps | tracked | calibration, held-out median (px) |", "|---|---|---|---|---|---|---|"]
    for name, c in first.items():
        depth = "x".join(map(str, c["depth"])) if c["depth"] else "-"
        lines.append(f"| {name} | {c['model']} | {'x'.join(map(str, c['resolution']))} | {depth} | {c['fps']} | "
                     f"{'yes' if c['tracked'] else 'no'} | {c['calibration_px']} |")
    tools = list(next(iter(takes.values()))["instruments"])
    lines += ["", "## Instruments (pooled over the takes)", "",
              "| instrument | coverage | views | in-view IoU (median) | contour (mm, median) | held-out IoU (median) | "
              "same samples, camera used | held-out contour (mm) | camera used | spikes / 100 samples | replay frames > 10 deg | "
              "jitter p95 (mm/frame²) | floating | below table > 5 mm | contact samples | of which penetration > 5 mm |",
              "|" + "---|" * 16]
    for x in tools:
        rows = [t["instruments"][x] for t in takes.values()]
        held = [v for t in takes.values() for cam in t.get("heldout", {}).values() for v in cam.get(x, {}).get("heldout_iou", [])]
        used = [v for t in takes.values() for cam in t.get("heldout", {}).values() for v in cam.get(x, {}).get("used_iou", [])]
        held_mm = [v for t in takes.values() for cam in t.get("heldout", {}).values()
                   for v in cam.get(x, {}).get("heldout_contour_mm", [])]
        used_mm = [v for t in takes.values() for cam in t.get("heldout", {}).values()
                   for v in cam.get(x, {}).get("used_contour_mm", [])]
        posed_n, n = sum(r["posed"] for r in rows), sum(r["samples"] for r in rows)
        pen = [p for r in rows for p in r["penetration_mm"]]
        lines.append(
            f"| {x} | {100 * posed_n / n:.1f}% ({posed_n}/{n}) | {np.average([r['views'] for r in rows], weights=[r['posed'] for r in rows]):.1f} | "
            f"{pooled([v for r in rows for v in r['in_view_iou']]):.3f} | {pooled([v for r in rows for v in r['in_view_contour_mm']]):.2f} | "
            f"{pooled(held):.3f} | {pooled(used):.3f} | {pooled(held_mm):.2f} | {pooled(used_mm):.2f} | "
            f"{100 * sum(r['spikes'] for r in rows) / posed_n:.1f} | "
            f"{100 * sum(r['rotation_jumps'] for r in rows) / sum(r['replay_steps'] for r in rows):.1f}% | "
            f"{np.mean([r['jitter_p95_mm'] for r in rows]):.2f} | {100 * sum(r['floating'] for r in rows) / posed_n:.1f}% | "
            f"{100 * sum(r['below_table_5mm'] for r in rows) / posed_n:.1f}% | "
            f"{100 * len(pen) / posed_n:.0f}% | {100 * np.mean(np.asarray(pen) > PENETRATION_MM) if pen else 0:.1f}% |")
    clash = sum(t["two_in_one_place"] for t in takes.values())
    lines += ["", f"Samples with two instruments in one place: {clash}."]
    for name, t in takes.items():
        for x, r in t.get("reference", {}).items():
            if r["tip_mm"]:       # the roll of the thin forceps and scalpel is not fixed by silhouettes
                roll = f", roll median {np.median(r['roll_deg']):.0f} deg" if x == "needle_holder" else ""
                lines.append(f"Reference ({name}, {x}, {r['samples']} samples): tip median {np.median(r['tip_mm']):.1f} mm, "
                             f"> 3 cm {sum(v > 30 for v in r['tip_mm'])}{roll}.")
    for name, t in takes.items():
        for r in t.get("end_marks", []):
            lines.append(f"Clicked {r['end']} ({name}, {r['time_s']} s, {r['instrument']}, {r['cameras']} cameras, clicks "
                         f"{r['click_spread_mm']:.1f} mm apart): {r['error_mm']:.1f} mm.")
        for label, rows in t.get("tip_marks", {}).items():
            if rows:
                lines.append(f"Clicked needle-holder tips ({name}, {label}, {len(rows)}): median {np.median([r['error_mm'] for r in rows]):.1f} mm "
                             f"({np.median([r['error_px'] for r in rows]):.0f} px); along the axis {np.median([r['along_mm'] for r in rows]):+.1f} mm, "
                             f"across {np.median(np.abs([r['across_mm'] for r in rows])):.1f} mm.")
    lines += ["", "## Hands", "", "| take | both hands | views / joint | ray residual (mm) | MANO to triangulated (mm) | "
              "jitter p95 (mm/frame²) | depth to mesh, median (mm) | within 5 mm | mesh vertices in free space |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, t in takes.items():
        h = t["hands"]
        depth = "| - | - | - |"
        if "depth" in h:
            mesh = next(iter(h["depth"]["mesh"]["methods"].values()))
            depth = (f"| {mesh['surface']['all']['median_mm']:.1f} | {mesh['surface']['all']['within_5mm_pct']:.0f}% | "
                     f"{mesh['vertex_free_space_pct']:.1f}% |")
        lines.append(f"| {name} | {100 * h['both_hands']:.1f}% | {h['views_per_joint']:.1f} | {h['ray_residual_mm']:.1f} | "
                     f"{h['mano_to_triangulated_mm']:.1f} | {h['jitter_p95_mm']:.1f} {depth}")
    lines += ["", "## Pad", "", "| take | size (mm) | top (mm) | posed | cameras | moved x / y (mm) | turned (deg) |", "|---|---|---|---|---|---|---|"]
    for name, t in takes.items():
        p = t["pad"]
        if p.get("absent"):
            lines.append(f"| {name} | absent | | | | | |")
        else:
            lines.append(f"| {name} | {p['size_mm'][0]:.0f} x {p['size_mm'][1]:.0f} | {p['top_mm']} | {p['posed']} | {p['cameras']:.1f} | "
                         f"{p['moved_mm'][0]:.0f} / {p['moved_mm'][1]:.0f} | {p['turned_deg']:.0f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    take = sub.add_parser("take")
    take.add_argument("session", type=Path)
    take.add_argument("work", type=Path)
    take.add_argument("--out", type=Path, required=True)
    take.add_argument("--heldout", nargs="*", default=[], metavar="CAMERA=TRACKS")
    take.add_argument("--hand-depth", type=Path, help="``compare`` report of the take's MANO hands")
    take.add_argument("--reference", type=Path)
    take.add_argument("--reference-range", type=float, nargs=2, default=(19., 28.))
    take.add_argument("--end-marks", type=Path, help="instrument ends clicked in several cameras (anchor-marks.json)")
    take.add_argument("--tip-marks", type=Path, help="needle-holder tips clicked in one camera (holdout-tips.json)")
    take.add_argument("--tip-marks-layout", type=Path, help="layout whose camera_offsets the tip clicks were made with")
    take.add_argument("--workers", type=int, default=WORKERS)
    tab = sub.add_parser("table")
    tab.add_argument("takes", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "table":
        print(table({p.stem: json.loads(p.read_text()) for p in args.takes}), end="")
        return
    hands_path = args.session / "recon" / "hands3d_wilor_mano_smoothed.npz"
    instruments, clash = instrument_metrics(args.session, args.work, hands_path, args.workers)
    result = dict(data=data_summary(args.session, args.work), instruments=instruments, two_in_one_place=clash,
                  hands=hand_metrics(hands_path, args.hand_depth), pad=pad_metrics(args.work))
    if args.heldout:
        result["heldout"] = heldout_metrics(args.session, args.work, hands_path,
                                            dict(h.split("=", 1) for h in args.heldout), args.workers)
    if args.reference:
        result["reference"] = reference_metrics(json.loads((args.work / "tracks.json").read_text()),
                                                json.loads(args.reference.read_text()), args.reference_range)
    if args.end_marks:
        result["end_marks"] = end_marks_metrics(args.session, args.work, args.end_marks)
    if args.tip_marks:
        heldout = dict(h.split("=", 1) for h in args.heldout)
        camera = json.loads(args.tip_marks.read_text())[0]["camera"]
        tracks = {"final": json.loads((args.work / "tracks-smoothed.json").read_text())}
        if camera in heldout:
            tracks[f"without {camera}"] = json.loads(Path(heldout[camera]).read_text())
        offsets = json.loads(args.tip_marks_layout.read_text())["camera_offsets"]
        result["tip_marks"] = tip_marks_metrics(args.session, args.work, args.tip_marks, offsets, tracks)
    args.out.write_text(json.dumps(result))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
