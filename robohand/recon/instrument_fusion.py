"""3D instrument poses from the per-camera masks of ``instrument_masks``, with no earlier track.

1. Still runs: consecutive samples whose masks stay put (IoU >= STILL_IOU in every camera that sees the
   instrument) form one node, fitted once.
2. Every node is fitted in parallel from seeds built from its own masks: each camera's mask axis is a plane; the
   pair of planes most other cameras agree with gives a 3D axis; four seeds cover which end is the tip and which
   end the hand hides. Each fit is refitted without the cameras that disagree (consensus); accepted fits are the
   node's candidates.
3. Viterbi picks one candidate per node: summed fit loss + MOTION_W x mean displacement of keypoints spread over
   the instrument per sample step (so a turn about its own axis costs too). Then every node is fitted again from
   the poses picked around it, which gives it the candidates consistent with its neighbours, and the Viterbi
   picks again.
4. Identity (first pass, from ``<work>/masks``): in each camera and 2D window, the tracked objects (named or not)
   are assigned to the fused instruments whose projections they cover best (Hungarian on summed IoU), where that is
   clear. The changed nodes are fitted again and steps 1-3 repeated. The relabelled masks can be saved for
   ``instrument_masks --repair``.

    python -m robohand.recon.instrument_fusion <session> <work dir> --hands <MANO npz>   -> <work>/tracks.json"""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .fit_tool_motion import supporting_views, view_evidence
from .instrument_catalog import INSTRUMENTS, PAD
from .instrument_masks import WINDOW
from . import pad_track
from .session import Session
from .tool_silhouettes import MaskView, Pose, cost, fit_pose, instrument_geometry, interpolate
from .track_instruments import FLAT_NORMAL, SKIN, Hands, camera_ray, drop_spikes, reference_points, supported

STILL_IOU = .8         # masks this similar on consecutive samples: the instrument did not move
KEYPOINTS = 12         # model vertices spread over the instrument; their mean displacement measures a change of pose
MOTION_W = 10.         # loss units per metre of mean keypoint displacement per sample step
SAME_M = .01           # candidates of one node closer than this (mean keypoint distance) are one
MIN_PX = 30
CTX = {}               # filled before the worker pool forks


def model_of(name):
    models = CTX.setdefault("models", {})
    if name not in models:
        models[name] = instrument_geometry(name, INSTRUMENTS[name].length_m)
    return models[name]


def mask(c, k, ti):
    d = CTX["masks"][c]
    return np.unpackbits(d["packed"][k, ti], axis=-1, count=d["shape"][1]).astype(bool)


def axis_line(c, m):
    """Native-pixel ends of the mask's principal axis, or None if the mask is not elongated."""
    y, x = np.nonzero(m)
    if len(x) < MIN_PX:
        return None
    xy = np.column_stack((x, y)) / CTX["masks"][c]["scale"] + CTX["masks"][c]["origin"]
    center = xy.mean(0)
    w, v = np.linalg.eigh(np.cov((xy - center).T))
    if w[1] < 4 * max(w[0], 1e-9):
        return None
    s = (xy - center) @ v[:, 1]
    lo, hi = np.percentile(s, [1, 99])
    return center + lo * v[:, 1], center + hi * v[:, 1]


def plane(c, line):
    camera = CTX["session"].cameras[c]
    center, a = camera_ray(camera, line[0])
    _, b = camera_ray(camera, line[1])
    n = np.cross(a, b)
    return center, n / np.linalg.norm(n)


def agrees(c, line, p, u):
    """Whether the 3D line p + t u projects onto camera c's mask axis (direction and offset)."""
    q = CTX["session"].cameras[c].project(np.array([p, p + .05 * u]))
    d2, dm = q[1] - q[0], line[1] - line[0]
    if np.linalg.norm(d2) < 1e-6 or np.linalg.norm(dm) < 1e-6:
        return False
    angle = abs(np.cross(d2, dm)) / (np.linalg.norm(d2) * np.linalg.norm(dm))
    offset = abs(np.cross(d2, (line[0] + line[1]) / 2 - q[0])) / np.linalg.norm(d2)
    return angle < .2 and offset < .02 * np.linalg.norm(dm) + 15


def seeds(name, lines):
    planes = {c: plane(c, l) for c, l in lines.items()}
    best = None
    for a, b in combinations(planes, 2):
        (ca, na), (cb, nb) = planes[a], planes[b]
        u = np.cross(na, nb)
        if np.linalg.norm(u) < .15:
            continue
        u /= np.linalg.norm(u)
        p = np.linalg.lstsq(np.vstack([na, nb, u]), np.array([na @ ca, nb @ cb, 0.]), rcond=None)[0]
        votes = sum(agrees(c, l, p, u) for c, l in lines.items())
        if best is None or votes > best[0]:
            best = (votes, p, u)
    if best is None:
        return []
    _, p, u = best
    ts = []                                       # the visible extent along the axis
    for c, line in lines.items():
        if not agrees(c, line, p, u):
            continue
        for end in line:
            o, r = camera_ray(CTX["session"].cameras[c], end)
            A = np.array([[u @ u, -u @ r], [u @ r, -r @ r]])
            try:
                t, s = np.linalg.solve(A, np.array([(o - p) @ u, (o - p) @ r]))
            except np.linalg.LinAlgError:
                continue
            if s > 0 and np.linalg.norm(p + t * u - (o + s * r)) < .03:
                ts.append(t)
    if len(ts) < 2:
        return []
    lo, hi = np.percentile(ts, [5, 95])
    local_back, local_tip = reference_points(name, model_of(name), INSTRUMENTS[name].length_m)
    span = np.linalg.norm(local_tip - local_back)

    def frame(axis, normal):
        axis = axis / np.linalg.norm(axis)
        second = normal - (normal @ axis) * axis
        second /= np.linalg.norm(second)
        return np.column_stack((axis, second, np.cross(axis, second)))
    out = []
    for sign in (1, -1):                          # which end is the tip
        direction = sign * u
        start, stop = (p + lo * u, p + hi * u) if sign > 0 else (p + hi * u, p + lo * u)
        for back in (start, stop - span * direction):          # which end the hand hides
            rotation = frame(span * direction, np.array([0., 0., 1.])) @ \
                frame(local_tip - local_back, np.asarray(FLAT_NORMAL[name])).T
            out.append(Pose(back - rotation @ local_back, Rotation.from_matrix(rotation), 0.))
    return out


def views_of(name, k):
    ti = CTX["tools"].index(name)
    index = int(CTX["indices"][k])
    views, lines = [], {}
    for c, d in CTX["masks"].items():
        m = mask(c, k, ti)
        if m.sum() < MIN_PX:
            continue
        b, g, r = cv2.imread(str(CTX["work"] / "frames" / c / f"{k:05d}.jpg")).astype(np.int16).transpose(2, 0, 1)
        m &= ~((r - b > SKIN["red_blue"]) & (r - g > SKIN["red_green"]))
        if m.sum() < MIN_PX:
            continue
        crop = {"origin": list(d["origin"]), "scale": [d["scale"]] * 2, "padding_px": 40}
        camera = CTX["session"].cameras[c]
        views.append((c, MaskView(camera, crop, m, CTX["hands"].mask(camera, crop, index, d["shape"]))))
        line = axis_line(c, m)
        if line is not None:
            lines[c] = line
    return views, lines


def keypoints(name, pose):
    """World positions of KEYPOINTS model vertices spread over the instrument (farthest first): unlike its two ends,
    they also move when the instrument turns about its own axis."""
    model, chosen = model_of(name), CTX.setdefault("keypoints", {})
    if name not in chosen:
        v = model.world_vertices(Pose(np.zeros(3), Rotation.identity(), 0.))
        pick = [int(np.argmin(v[:, 0]))]
        far = np.linalg.norm(v - v[pick[0]], axis=1)
        while len(pick) < KEYPOINTS:
            pick.append(int(far.argmax()))
            far = np.minimum(far, np.linalg.norm(v - v[pick[-1]], axis=1))
        chosen[name] = pick
    return model.world_vertices(pose)[chosen[name]]


def distance(a, b):
    """Mean keypoint distance (m) of two candidates."""
    return float(np.linalg.norm(a[3] - b[3], axis=1).mean())


def fit_one(name, k, views, seed):
    """Fit from ``seed``, refit without the disagreeing cameras: (pose, loss, cameras, keypoints) or None."""
    model = model_of(name)
    pose, _ = fit_pose(model, [v for _, v in views], seed)
    keep = supporting_views(view_evidence([v for _, v in views], model, pose))
    used = [(c, v) for c, v in views if c in keep]
    if len(used) < 3:
        return None
    if len(used) < len(views):
        pose, _ = fit_pose(model, [v for _, v in used], pose)
    loss = cost([v for _, v in used], model, pose)
    if loss > 1.35 or not supported(model, CTX["hands"], pose, int(CTX["indices"][k])):
        return None
    return pose, float(loss), [c for c, _ in used], keypoints(name, pose)


def add(out, got):
    if got and all(distance(got, c) > SAME_M for c in out):
        out.append(got)


def candidates(task):
    name, k = task
    views, lines = views_of(name, k)
    out = []
    if len(views) >= 3 and len(lines) >= 2:
        for seed in seeds(name, lines):
            add(out, fit_one(name, k, views, seed))
    return name, k, out


def refit(task):
    name, k, seed = task
    views, _ = views_of(name, k)
    return name, k, fit_one(name, k, views, seed) if len(views) >= 3 else None


def still_runs(ti):
    runs, current = [], [0]
    previous = {c: mask(c, 0, ti) for c in CTX["masks"]}
    for k in range(1, len(CTX["indices"])):
        now = {c: mask(c, k, ti) for c in CTX["masks"]}
        seen = [c for c in now if now[c].sum() >= MIN_PX and previous[c].sum() >= MIN_PX]
        if len(seen) >= 2 and all((now[c] & previous[c]).sum() >= STILL_IOU * (now[c] | previous[c]).sum() for c in seen):
            current.append(k)
        else:
            runs.append(current)
            current = [k]
        previous = now
    return runs + [current]


def viterbi(nodes):
    """nodes: [(first sample, last sample, candidates)]; returns {node position: picked candidate}."""
    live = [(i, n) for i, n in enumerate(nodes) if n[2]]
    if not live:
        return {}
    weight = lambda n: np.array([c[1] * (n[1] - n[0] + 1) ** .5 for c in n[2]])
    score, back = [weight(live[0][1])], []
    for (_, prev), (_, cur) in zip(live, live[1:]):
        steps = max(1, cur[0] - prev[1])
        move = np.array([[distance(p, c) for p in prev[2]] for c in cur[2]])
        total = score[-1][None, :] + MOTION_W * move / steps
        back.append(total.argmin(1))
        score.append(total.min(1) + weight(cur))
    pick = [int(score[-1].argmin())]
    for j in range(len(live) - 1, 0, -1):
        pick.append(int(back[j - 1][pick[-1]]))
    return {i: n[2][p] for (i, n), p in zip(live, reversed(pick))}


def link(x, nodes, found):
    """Viterbi over the nodes' candidates, less the spikes left: {sample: candidate}."""
    picked = viterbi([(a, b, found[(x, k)]) for a, b, k in nodes])
    est = {k: c for i, c in picked.items() for k in range(nodes[i][0], nodes[i][1] + 1)}
    spikes = set(drop_spikes({int(CTX["indices"][k]): c[0] for k, c in est.items()}, CTX["times"],
                             INSTRUMENTS[x].length_m))
    return {k: c for k, c in est.items() if int(CTX["indices"][k]) not in spikes}


def around(x, nodes, picks):
    """Seeds to fit each node again from: the poses picked just before and after it (within 2 windows) where they
    differ from its own, and their interpolation where it has none."""
    ks = sorted(picks)
    for first, last, k in nodes:
        before = [j for j in ks if first - 2 * WINDOW <= j < first][-1:]
        after = [j for j in ks if last < j <= last + 2 * WINDOW][:1]
        own = picks.get(k)
        for j in before + after:
            if own is None or distance(own, picks[j]) > SAME_M:
                yield x, k, picks[j][0]
        if own is None and before and after:
            a, b = before[0], after[0]
            yield x, k, interpolate(picks[a][0], picks[b][0], (k - a) / (b - a))


def fuse(pool, found):
    tools, n = CTX["tools"], len(CTX["indices"])
    nodes = {}
    for ti, x in enumerate(tools):
        nodes[x] = []
        for run in still_runs(ti):      # each run is fitted on its sample (among the first 8) seen by most cameras
            counts = [sum(mask(c, k, ti).sum() >= MIN_PX for c in CTX["masks"]) for k in run[:8]]
            nodes[x].append((run[0], run[-1], run[int(np.argmax(counts))]))
    tasks = [(x, k) for x in tools for _, _, k in nodes[x] if (x, k) not in found]
    print(f"nodes {dict((x, len(r)) for x, r in nodes.items())}; {len(tasks)} fits", flush=True)
    found.update({(x, k): c for x, k, c in pool.map(candidates, tasks, chunksize=1)})
    picks = {x: link(x, nodes[x], found) for x in tools}
    todo = [task for x in tools for task in around(x, nodes[x], picks[x])]
    for x, k, got in pool.map(refit, todo, chunksize=1):
        add(found[(x, k)], got)
    print(f"{len(todo)} fits from the neighbours' poses", flush=True)
    picks = {x: link(x, nodes[x], found) for x in tools}
    print("poses per instrument", {x: len(p) for x, p in picks.items()}, f"of {n} samples", flush=True)
    return picks


ASSIGN_IOU = .25       # mean IoU over a window an object needs with a fused projection to be named after it


def object_scores(c):
    """S[window, object, tool]: summed IoU of camera c's tracked object with each instrument's fused projection."""
    camera, d, tools = CTX["session"].cameras[c], CTX["masks"][c], CTX["tools"]
    objects = CTX["objects"][c]
    n = len(CTX["indices"])
    scores = np.zeros((int(np.ceil(n / WINDOW)), len(objects), len(tools)))
    seen = np.zeros((int(np.ceil(n / WINDOW)), len(tools)))
    for k in range(n):
        projections = [None if (got := CTX["picks"][x].get(k)) is None else model_of(x).silhouette(
            camera, model_of(x).world_vertices(got[0]), d["origin"], np.array([d["scale"]] * 2), d["shape"]) for x in tools]
        for j, projection in enumerate(projections):
            if projection is None or projection.sum() < MIN_PX:
                continue
            seen[k // WINDOW, j] += 1
            for o in range(len(objects)):
                m = np.unpackbits(objects[o, k], axis=-1, count=d["shape"][1]).astype(bool)
                if m.sum() >= MIN_PX:
                    scores[k // WINDOW, o, j] += (m & projection).sum() / max(1, (m | projection).sum())
    return c, scores, seen


def reassign(pool):
    """Per camera and window, name tracked objects after the fused instrument whose projection they cover best
    (Hungarian), where the other cameras' fused pose is clear; returns the changed (tool, sample)."""
    from scipy.optimize import linear_sum_assignment
    tools, changed = CTX["tools"], set()
    n = len(CTX["indices"])
    for c, scores, seen in pool.map(object_scores, [c for c in CTX["masks"] if c in CTX["objects"]]):
        objects, d = CTX["objects"][c], CTX["masks"][c]
        for w, S in enumerate(scores):
            if not S.size:
                continue
            rows, cols = linear_sum_assignment(-S)
            a, b = w * WINDOW, min(n, (w + 1) * WINDOW)
            for o, j in zip(rows, cols):
                if seen[w, j] == 0 or S[o, j] < ASSIGN_IOU * seen[w, j]:
                    continue
                new = objects[o, a:b]
                if not np.array_equal(new, d["packed"][a:b, j]):
                    d["packed"][a:b, j] = new
                    changed |= {(tools[j], k) for k in range(a, b)}
                    print(f"assign {c} samples {a}-{b - 1}: object {o} -> {tools[j]} (mean IoU {S[o, j] / seen[w, j]:.2f})", flush=True)
    return changed


def write(picks, path):
    out = {"session": str(CTX["session_dir"]), "frames": len(CTX["times"]),
           "time_s": [float(CTX["times"][0]), float(CTX["times"][-1])], "holdout_cameras": [],
           "pad": pad_track.load(CTX["work"]) or PAD, "tools": {}}
    for x in CTX["tools"]:
        _, tip = reference_points(x, model_of(x), INSTRUMENTS[x].length_m)
        offset = float(np.linalg.norm(tip))
        rows = [dict(c[0].anchor(int(CTX["indices"][k]), "silhouette", offset), cameras=c[2], loss=round(c[1], 3))
                for k, c in sorted(picks[x].items())]
        out["tools"][x] = {"anchors": rows, "length_m": INSTRUMENTS[x].length_m,
                           "max_gap_frames": 2 * int(np.median(np.diff(CTX["indices"])))}
    Path(path).write_text(json.dumps(out))


def setup(session_dir, work, hands, masks_dir="masks"):
    samples = json.loads((work / "samples.json").read_text())
    session = Session(session_dir)
    for c, offset in samples["camera_offsets"].items():
        session.cameras[c].offset = offset
    masks = {}
    for path in sorted((work / masks_dir).glob("*.npz")):
        z = np.load(path)
        info = samples["cameras"][path.stem]
        masks[path.stem] = dict(packed=z["masks"], shape=tuple(z["shape"]), scale=info["scale"],
                                origin=np.asarray(info.get("roi", [0, 0])[:2], float))
        tools = [str(t) for t in z["tools"]]
    objects = {}
    if masks_dir == "masks":                       # the tracked objects behind the first pass's labels
        for path in sorted((work / "objects").glob("*.npz")):
            objects[path.stem] = np.load(path)["masks"]
    CTX.update(session_dir=session_dir, work=work, session=session, hands=Hands(hands), masks=masks, tools=tools,
               objects=objects,
               indices=np.asarray(samples["indices"]), times=np.asarray(samples["times"]))


def run(session_dir, work, hands, workers=128, masks_dir="masks", out="tracks.json", relabelled=None):
    """Fuse ``<work>/<masks_dir>`` into ``<work>/<out>``; ``relabelled`` names a folder for the relabelled masks."""
    started = time.time()
    setup(session_dir, work, hands, masks_dir)
    found = {}
    with get_context("fork").Pool(workers) as pool:
        CTX["picks"] = fuse(pool, found)
    with get_context("fork").Pool(min(workers, len(CTX["masks"]))) as pool:
        changed = reassign(pool) if CTX["objects"] else set()
    if changed:
        for key in changed:
            found.pop(key, None)
        with get_context("fork").Pool(workers) as pool:            # forked again so the workers see the relabelled masks
            CTX["picks"] = fuse(pool, found)
    write(CTX["picks"], work / out)
    if relabelled:
        (work / relabelled).mkdir(exist_ok=True)
        for c, d in CTX["masks"].items():
            np.savez_compressed(work / relabelled / f"{c}.npz", masks=d["packed"], shape=np.array(d["shape"]),
                                tools=np.array(CTX["tools"]))
    print(f"-> {work / out} in {time.time() - started:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--hands", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--masks", default="masks", help="mask folder inside the work dir")
    parser.add_argument("--out", default="tracks.json")
    parser.add_argument("--relabelled", help="folder to save the relabelled masks in")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.session, args.work, args.hands, args.workers, args.masks, args.out, args.relabelled)


if __name__ == "__main__":
    main()
