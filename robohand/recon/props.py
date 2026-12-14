"""Props of the tray-preparation task: the metal tray, the two round canisters (gauze, cotton) with their lids, and the
green drape. Rough poses, sampled like the instruments (``<work>/samples.json``, ``<work>/frames``).

1. masks    per camera and sample, SAM 3 by text: the tray (one instance), every lid and every canister instance,
            and the drape (all its pieces). Written to ``<work>/props/<camera>.npz``.
2. measure  sizes from the take without hands (``recordings/tools_only``): the tray is a box, a closed canister a
            cylinder. See ``measure``.
3. fit      the tray lies flat (x, y, yaw per sample); the canisters stand still (x, y once per take); a lid is on its
            canister unless no camera finds a lid there, and then it is a disc fitted in 6-DoF to the lid masks away
            from both canisters; the drape is a height map from the RealSense depth inside its masks.

    python -m robohand.recon.props masks <work> <camera> --device cuda:0
    python -m robohand.recon.props measure <tools-only session> <out.json> --device cuda:0
    python -m robohand.recon.props fit <session> <work> <hands> <sizes.json>

Writes ``<work>/props.json``; ``sim.tool_replay`` shows the props when the tracks carry them under ``"props"``."""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .instrument_common import Hands, camera_ray, iou
from .session import Session
from .tool_silhouettes import InstrumentGeometry, MaskView, Pose, cost

PROMPTS = {"tray": "metal tray", "lid": "metal lid", "canister": "round metal container", "cloth": "green cloth"}
SCORE = {"tray": .5, "lid": .5, "canister": .5, "cloth": .3}
MAX_INSTANCES = 6
CTX = {}


# -- 1. masks --------------------------------------------------------------------------------------------------------

def segment(sam, bgr):
    """{prop: [(mask, score), ...]} of one image, best first."""
    from PIL import Image
    torch, processor = sam.torch, sam.processor
    h, w = bgr.shape[:2]
    min_px = max(20, int(2e-5 * h * w))
    out = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        for prop, text in PROMPTS.items():
            processor.reset_all_prompts(state)
            found = processor.set_text_prompt(text, state)
            masks = found["masks"].detach().cpu().numpy().reshape(-1, h, w).astype(bool)
            scores = found["scores"].detach().float().cpu().numpy().ravel()
            keep = [(m, float(s)) for m, s in zip(masks, scores) if s >= SCORE[prop] and m.sum() >= min_px]
            out[prop] = sorted(keep, key=lambda f: -f[1])[:MAX_INSTANCES]
    return out


def labels(instances, shape):
    out = np.zeros(shape, np.uint8)
    for i, (m, _) in enumerate(instances[::-1]):          # the best scored on top
        out[m] = len(instances) - i
    return out


def masks(work, camera, device):
    from ..motion.segmentation import Sam3Segmenter
    frames = sorted((work / "frames" / camera).glob("*.jpg"))
    sam = Sam3Segmenter("data/models/sam3/sam3.pt", device, .2)
    shape = cv2.imread(str(frames[0])).shape[:2]
    n, started = len(frames), time.time()
    tray = np.zeros((n,) + shape, bool)
    cloth = np.zeros((n,) + shape, bool)
    lid = np.zeros((n,) + shape, np.uint8)
    canister = np.zeros((n,) + shape, np.uint8)
    previous = None
    for k, path in enumerate(frames):
        found = segment(sam, cv2.imread(str(path)))
        if found["tray"]:
            # the tray does not jump: prefer the instance on top of the last one
            best = max(found["tray"], key=lambda f: (iou(f[0], previous) if previous is not None else 0, f[1]))
            tray[k] = previous = best[0]
        lid[k] = labels(found["lid"], shape)
        canister[k] = labels(found["canister"], shape)
        for m, _ in found["cloth"]:
            cloth[k] |= m
    (work / "props").mkdir(exist_ok=True)
    np.savez_compressed(work / "props" / f"{camera}.npz", tray=np.packbits(tray, axis=-1), cloth=np.packbits(cloth, axis=-1),
                        lid=lid, canister=canister, shape=np.array(shape))
    print(f"{camera}: tray on {int((tray.sum((1, 2)) > 0).sum())}, lids on {int((lid.max((1, 2)) > 0).sum())}, "
          f"cloth on {int((cloth.sum((1, 2)) > 0).sum())} of {n} samples in {time.time() - started:.0f} s", flush=True)


# -- shapes ----------------------------------------------------------------------------------------------------------

DOWN = 2                      # masks are compared at half the stored frame size
MIN_PX = 30                   # of a half-size mask
MIN_CAMERAS = 2
TRAY_LOSS = .7


class Box:
    """A box of ``size`` (m) standing on z0 under a ``Pose``: the tray. Shaped like ``InstrumentGeometry``."""

    def __init__(self, size, z0=0.):
        half = np.abs(np.asarray(size, float)) / 2
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        self.local = corners * half + [0, 0, z0 + half[2]]
        self.splits = np.array([], int)

    def world_vertices(self, pose):
        return pose.rotation.apply(self.local) + pose.position

    silhouette = InstrumentGeometry.silhouette


def tray_geometry(size, z0=0.):
    return Box(size, z0)


def lid_geometry(radius, thickness):
    """A disc around its own z axis, centred on the origin."""
    return InstrumentGeometry(f'<mujoco><worldbody><body name="lid"><freejoint/><geom type="cylinder" '
                              f'size="{radius} {thickness / 2}"/></body></worldbody></mujoco>')


class Cylinders:
    """Upright cylinders of one radius from z0 to z1, at the (x, y) pairs (m) given as the pose: the canisters. Shaped
    like ``InstrumentGeometry`` for ``tool_silhouettes.cost``."""

    def __init__(self, radius, z0, z1, count):
        a = np.arange(32) * np.pi / 16
        ring = np.column_stack((np.cos(a), np.sin(a))) * radius
        self.local = np.vstack([np.column_stack((ring, np.full(32, z0))), np.column_stack((ring, np.full(32, z1)))])
        self.splits = np.cumsum([64] * count)[:-1]

    def world_vertices(self, xy):
        return np.concatenate([self.local + [x, y, 0.] for x, y in np.asarray(xy, float).reshape(-1, 2)])

    silhouette = InstrumentGeometry.silhouette


def flat_pose(x_mm, y_mm, yaw_deg, z=0.):
    return Pose(np.array([x_mm / 1000, y_mm / 1000, z]), Rotation.from_euler("z", yaw_deg, degrees=True), 0.)


def axis_rotation(axis):
    """A rotation taking z to ``axis``."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    v = np.cross([0, 0, 1.], axis)
    if np.linalg.norm(v) < 1e-9:
        return Rotation.identity() if axis[2] > 0 else Rotation.from_euler("x", 180, degrees=True)
    return Rotation.from_rotvec(v / np.linalg.norm(v) * np.arccos(np.clip(axis[2], -1, 1)))


def nearest_point(rays):
    """Least-squares meeting point of rays (centre, unit direction)."""
    a, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in rays:
        p = np.eye(3) - np.outer(d, d)
        a, b = a + p, b + p @ c
    return np.linalg.lstsq(a, b, rcond=None)[0]


def plane_point(camera, uv, z):
    centre, direction = camera_ray(camera, uv)
    return centre + direction * (z - centre[2]) / direction[2] if direction[2] < 0 else None


# -- views of one sample ---------------------------------------------------------------------------------------------

def load_masks(work, samples, session):
    """Half-size masks of every camera: {camera: {prop: array (n, h, w)}} plus each camera's crop."""
    out = {}
    for path in sorted((work / "props").glob("*.npz")):
        c = path.stem
        z = np.load(path)
        h, w = (int(v) for v in z["shape"])
        size = (w // DOWN, h // DOWN)
        half = lambda a: np.stack([cv2.resize(f, size, interpolation=cv2.INTER_NEAREST) for f in a])
        info = samples["cameras"][c]
        out[c] = {"tray": half(np.unpackbits(z["tray"], axis=-1, count=w)).astype(bool),
                  "cloth": half(np.unpackbits(z["cloth"], axis=-1, count=w)).astype(bool),
                  "lid": half(z["lid"]), "canister": half(z["canister"]),
                  "crop": {"origin": list(map(float, info["roi"][:2])), "scale": [info["scale"] / DOWN] * 2},
                  "full_crop": {"origin": list(map(float, info["roi"][:2])), "scale": [info["scale"]] * 2}}
        if c in samples.get("camera_offsets", {}):
            session.cameras[c].offset = samples["camera_offsets"][c]
    return out


def hand_mask(c, k, shape):
    hands = CTX.get("hands")
    if hands is None:
        return np.zeros(shape, bool)
    return hands.mask(CTX["session"].cameras[c], CTX["masks"][c]["crop"], int(CTX["indices"][k]), shape)


def view(c, k, mask, padding=None):
    crop = dict(CTX["masks"][c]["crop"])
    if padding:
        crop["padding_px"] = padding
    return MaskView(CTX["session"].cameras[c], crop, mask, hand_mask(c, k, mask.shape))


def centre_uv(c, mask):
    ys, xs = np.nonzero(mask)
    crop = CTX["masks"][c]["crop"]
    return np.array([xs.mean(), ys.mean()]) / crop["scale"][0] + crop["origin"]


# -- 2. sizes from the take without hands ----------------------------------------------------------------------------

def fit_tray(k, size, z0, start=None):
    """(x mm, y mm, yaw deg), loss and camera count of the tray on sample k, or None."""
    cams = [c for c in CTX["masks"] if CTX["masks"][c]["tray"][k].sum() >= MIN_PX]
    if len(cams) < MIN_CAMERAS:
        return k, None
    views = [view(c, k, CTX["masks"][c]["tray"][k], 10 ** 4) for c in cams]
    model = tray_geometry(size, z0)
    loss = lambda p: cost(views, model, flat_pose(*p))
    if start is None:
        points = [p for c in cams if (p := plane_point(CTX["session"].cameras[c],
                                                       centre_uv(c, CTX["masks"][c]["tray"][k]), z0 + size[2] / 2)) is not None]
        if not points:
            return k, None
        x, y = 1000 * np.median(points, axis=0)[:2]
        starts = sorted(((loss(p), p) for p in ([x, y, a] for a in range(0, 180, 15))), key=lambda s: s[0])[:2]
    else:
        starts = [(loss(start), start)]
    best = min((minimize(loss, p, method="Powell", options={"xtol": .2, "ftol": 1e-4}) for _, p in starts),
               key=lambda r: r.fun)
    return k, (best.x.tolist(), float(best.fun), len(views))


def canister_views(ks, prop="canister"):
    return [view(c, k, CTX["masks"][c][prop][k] > 0, 10 ** 4) for k in ks for c in CTX["masks"]
            if (CTX["masks"][c][prop][k] > 0).sum() >= MIN_PX]


def canister_start(ks, z):
    """Two (x, y) mm, from the instance centres of all views met with the plane at height z."""
    from scipy.cluster.vq import kmeans2
    points = []
    for k in ks:
        for c, d in CTX["masks"].items():
            for label in range(1, d["canister"][k].max() + 1):
                m = d["canister"][k] == label
                if m.sum() >= MIN_PX and (p := plane_point(CTX["session"].cameras[c], centre_uv(c, m), z)) is not None:
                    points.append(p[:2])
    centres, _ = kmeans2(np.array(points) * 1000, 2, minit="++", seed=1)
    return centres.ravel()


def measure(session_dir, out, device):
    """Sizes of the tray, the canisters and their lids from one frame per camera of ``session_dir`` (``tools_only``):
    masks into ``data/artifacts/tool-fit/props-measure``, then a box and two cylinders fitted to them."""
    work = Path("data/artifacts/tool-fit/props-measure")
    samples = json.loads((work / "samples.json").read_text())
    session = Session(session_dir)
    CTX.update(session=session, masks=load_masks(work, samples, session), indices=[0])
    # tray: a box on the board, size free
    views = [view(c, 0, CTX["masks"][c]["tray"][0], 10 ** 4) for c in CTX["masks"] if CTX["masks"][c]["tray"][0].sum() >= MIN_PX]
    loss = lambda q: cost(views, tray_geometry(np.asarray(q[3:]) / 1000), flat_pose(*q[:3]))
    x, y = 1000 * np.median([plane_point(session.cameras[c], centre_uv(c, CTX["masks"][c]["tray"][0]), .012)
                             for c in CTX["masks"] if CTX["masks"][c]["tray"][0].sum() >= MIN_PX], axis=0)[:2]
    starts = sorted(((loss(q), q) for q in ([x, y, a, 190, 130, 25] for a in range(0, 180, 10))), key=lambda s: s[0])[:3]
    r = min((minimize(loss, q, method="Powell", bounds=[(None, None)] * 3 + [(120, 320), (80, 240), (10, 50)],
                      options={"xtol": .2, "ftol": 1e-5}) for _, q in starts), key=lambda r: r.fun)
    tray = {"size_m": (r.x[3:] / 1000).tolist(), "loss": float(r.fun), "cameras": len(views)}
    # canisters: two cylinders with their lids on, radius and height free
    views = canister_views([0])
    start = canister_start([0], .035)
    r = minimize(lambda q: cost(views, Cylinders(abs(q[4]) / 1000, 0., abs(q[5]) / 1000, 2), q[:4] / 1000), [*start, 45, 70],
                 method="Powell", options={"xtol": .2, "ftol": 1e-5})
    xy, radius, height = r.x[:4] / 1000, r.x[4] / 1000, r.x[5] / 1000
    canisters = {"radius_m": radius, "height_m": height, "loss": float(r.fun), "cameras": len(views)}
    # lids: the top band of the same cylinders, radius and thickness free
    views = canister_views([0], "lid")
    r = minimize(lambda q: cost(views, Cylinders(q[0] / 1000, height - q[1] / 1000, height, 2), xy), [1000 * radius + 1, 18],
                 method="Powell", bounds=[(30, 80), (5, 40)], options={"xtol": .2, "ftol": 1e-5})
    lid = {"radius_m": r.x[0] / 1000, "thickness_m": r.x[1] / 1000, "loss": float(r.fun), "cameras": len(views)}
    result = {"tray": tray, "canister": canisters, "lid": lid, "measured_on": str(session_dir)}
    Path(out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


# -- 3. poses over the take ------------------------------------------------------------------------------------------

def projected(c, model, pose, shape):
    crop = CTX["masks"][c]["crop"]
    return model.silhouette(CTX["session"].cameras[c], model.world_vertices(pose), np.asarray(crop["origin"]),
                            np.asarray(crop["scale"]), shape)


def lid_states(k, canisters):
    """Per canister: cameras that see a lid on it, cameras that could, and the free lid masks (away from both
    canisters) of each camera. ``canisters`` (m) goes to the forked workers as an argument."""
    CTX["canisters"] = canisters
    sizes = CTX["sizes"]
    radius, height, thickness = sizes["canister"]["radius_m"], sizes["canister"]["height_m"], sizes["lid"]["thickness_m"]
    tops = Cylinders(sizes["lid"]["radius_m"], height - thickness, height, 1)
    bodies = Cylinders(radius * 1.15, 0., height, 2)
    on, could, free = np.zeros(2, int), np.zeros(2, int), {}
    for c, d in CTX["masks"].items():
        labels_ = d["lid"][k]
        shape = labels_.shape
        hands = hand_mask(c, k, shape)
        near = projected(c, bodies, CTX["canisters"], shape)
        loose = np.zeros(shape, bool)
        for j, xy in enumerate(CTX["canisters"].reshape(2, 2)):
            top = projected(c, tops, xy, shape)
            if top.sum() < MIN_PX or (top & hands).sum() > .5 * top.sum():
                continue
            could[j] += 1
            on[j] += any(((labels_ == i) & top).sum() > .4 * min(top.sum(), (labels_ == i).sum())
                         for i in range(1, labels_.max() + 1))
        for i in range(1, labels_.max() + 1):
            m = labels_ == i
            if (m & near).sum() < .2 * m.sum() and not (m & d["tray"][k]).sum() > .5 * m.sum():
                loose |= m
        if loose.sum() >= MIN_PX // 2:
            free[c] = loose
    return k, on, could, free


def fit_lid(k, free, size, seeds=()):
    """6-DoF of a disc on the free lid masks of sample k: (position m, quaternion wxyz), loss, cameras; or None."""
    if len(free) < MIN_CAMERAS:
        return None
    views = [view(c, k, m) for c, m in free.items()]
    model = lid_geometry(*size)
    rays = [camera_ray(CTX["session"].cameras[c], centre_uv(c, m)) for c, m in free.items()]
    centre = nearest_point(rays)
    loss = lambda p: cost(views, model, Pose(p[:3] / 1000, Rotation.from_rotvec(p[3:6]), 0.))
    golden = np.pi * (3 - np.sqrt(5))
    axes = [(np.cos(golden * i) * np.sqrt(1 - z * z), np.sin(golden * i) * np.sqrt(1 - z * z), z)
            for i, z in enumerate(np.linspace(.05, .95, 14))]
    starts = [np.r_[1000 * centre, axis_rotation(a).as_rotvec()] for a in axes]
    starts += [np.r_[1000 * np.asarray(p), Rotation.from_quat(q, scalar_first=True).as_rotvec()] for p, q in seeds]
    starts = sorted(((loss(p), p) for p in starts), key=lambda s: s[0])[:3]
    best = min((minimize(loss, p, method="Powell", options={"xtol": .3, "ftol": 1e-4}) for _, p in starts),
               key=lambda r: r.fun)
    rotation = Rotation.from_rotvec(best.x[3:6])
    return (best.x[:3] / 1000).tolist(), rotation.as_quat(scalar_first=True).tolist(), float(best.fun), len(views)


def lid_work(k, j, free):
    return k, j, fit_lid(k, free, (CTX["sizes"]["lid"]["radius_m"], CTX["sizes"]["lid"]["thickness_m"]))


def smooth_flat(rows, n, period=np.pi):
    """Running median, then Gaussian, of (x, y, yaw) rows {k: (x mm, y mm, yaw deg)}; samples between take their
    neighbours' interpolation."""
    ks = np.array(sorted(rows))
    p = np.array([rows[k] for k in ks], float)
    p[:, 2] = np.degrees(np.unwrap(np.radians(p[:, 2]), period=period))
    full = np.column_stack([np.interp(np.arange(n), ks, p[:, i]) for i in range(3)])
    full = median_filter(full, size=(5, 1), mode="nearest")
    return gaussian_filter1d(full, 1., axis=0, mode="nearest")


CELL = .01                    # drape height map cell (m)
DRAPE_TOP = .065              # the drape folded over the tray reaches ~50 mm; higher points are hands or lids
HAND_COLUMN = .02             # depth points this close (xy) to a hand and higher than 2 cm are left out
SPIKE = .015                  # a cell this far above the median of its 7 x 7 neighbours is a stray point
DEPTH_CAMERAS = ("d405", "d405_3", "d435_1", "d435_2")


def fill(heights, known, sigma):
    """Heights inside ``known`` spread into the rest by normalized Gaussian convolution."""
    weight = gaussian_filter(known.astype(float), sigma)
    return gaussian_filter(np.where(known, heights, 0.), sigma) / np.maximum(weight, 1e-9), weight > 1e-3


def drape(session, work, samples, tray):
    """Height map of the drape on each sample from the RealSense depth inside its masks (tray, lids, canisters and
    hands left out), on a CELL grid over the board frame. Cells the depth misses inside the drape's outline (under
    the tray, behind hands) take their neighbours' heights. Writes ``<work>/props-drape.npz``."""
    from .validate import depth_frames, masked_cloud
    n = len(samples["indices"])
    times = np.asarray(samples["times"])[samples["indices"]]
    clouds = [[] for _ in range(n)]
    grow = np.ones((7, 7), np.uint8)
    for c in DEPTH_CAMERAS:
        if c not in CTX["masks"] or not (session.folder / f"{c}_depth_raw.mkv").exists():
            continue
        camera = session.cameras[c]
        z = np.load(work / "props" / f"{c}.npz")
        h, w = (int(v) for v in z["shape"])
        crop = CTX["masks"][c]["full_crop"]
        by_frame = {}
        for k, position in enumerate(camera.frames_at(times)):
            by_frame.setdefault(int(camera.frames[position]), []).append(k)
        for index, depth in depth_frames(session, c, by_frame):
            for k in by_frame[index]:
                cloth = np.unpackbits(z["cloth"][k], axis=-1, count=w).astype(bool)
                other = np.unpackbits(z["tray"][k], axis=-1, count=w).astype(bool) | (z["lid"][k] > 0) | (z["canister"][k] > 0)
                other |= CTX["hands"].mask(camera, crop, int(CTX["indices"][k]), (h, w))
                keep = cloth & ~cv2.dilate(other.astype(np.uint8), grow).astype(bool)
                if keep.sum() < 100:
                    continue
                try:
                    points = masked_cloud(camera, depth, keep, np.asarray(crop["origin"]), np.asarray(crop["scale"]), stride=3)
                except cv2.error:                                  # no valid depth inside the mask
                    continue
                clouds[k].append(points[(points[:, 2] > -.01) & (points[:, 2] < DRAPE_TOP)])
    clouds = [np.concatenate(c) if c else np.zeros((0, 3), np.float32) for c in clouds]
    from scipy.spatial import cKDTree
    for k, points in enumerate(clouds):          # under a hand, the depth inside the cloth mask is mostly hand or forearm
        hand = CTX["hands"].vertices[int(CTX["indices"][k])].reshape(-1, 3)
        hand = hand[np.isfinite(hand).all(1)]
        if len(hand) and len(points):
            near, _ = cKDTree(hand[:, :2]).query(points[:, :2], distance_upper_bound=HAND_COLUMN)
            clouds[k] = points[~(np.isfinite(near) & (points[:, 2] > .02))]
    every = np.concatenate(clouds)
    lo, hi = np.percentile(every[:, :2], .5, axis=0) - .03, np.percentile(every[:, :2], 99.5, axis=0) + .03
    nx, ny = (np.ceil((hi - lo) / CELL).astype(int) + 1)
    heights = np.full((n, ny, nx), np.nan, np.float32)
    shapes = np.zeros((n, ny, nx), bool)
    gx, gy = np.meshgrid(lo[0] + CELL * np.arange(nx), lo[1] + CELL * np.arange(ny))
    for k, points in enumerate(clouds):
        ix, iy = np.floor((points[:, :2] - lo) / CELL).astype(int).T
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        cell, zs = iy[ok] * nx + ix[ok], points[ok, 2]
        count = np.bincount(cell, minlength=nx * ny)
        mean = np.bincount(cell, zs, minlength=nx * ny) / np.maximum(count, 1)
        near = np.abs(zs - mean[cell]) < .012                  # second pass without the stray points
        count = np.bincount(cell[near], minlength=nx * ny)
        mean = (np.bincount(cell[near], zs[near], minlength=nx * ny) / np.maximum(count, 1)).reshape(ny, nx)
        known = count.reshape(ny, nx) >= 3
        # narrow spikes (a hand edge or forceps inside the cloth mask) give way to their neighbours
        rough, _ = fill(mean, known, 1.)
        rough = np.where(known, mean, np.nan_to_num(rough))
        known &= ~(mean - median_filter(rough, 7) > SPIKE)
        outline = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
        under = np.zeros((ny, nx), bool)
        if tray is not None and k >= tray["first"]:              # the drape goes on under the tray
            x, y, yaw = tray["poses"][k]
            local = Rotation.from_euler("z", -yaw, degrees=True).apply(
                np.column_stack((gx.ravel() - x / 1000, gy.ravel() - y / 1000, np.zeros(gx.size))))
            under = ((np.abs(local[:, 0]) < tray["size"][0] / 2 + CELL) &
                     (np.abs(local[:, 1]) < tray["size"][1] / 2 + CELL)).reshape(ny, nx)
            outline |= under
        from scipy.ndimage import binary_fill_holes
        outline = binary_fill_holes(outline)
        filled, _ = fill(mean, known, 1.)
        wide, _ = fill(mean, known, 4.)
        filled = np.where(known, mean, np.where(np.isfinite(filled) & (gaussian_filter(known.astype(float), 1.) > .05), filled, wide))
        filled = gaussian_filter(filled, .7)
        if under.any():                                          # pressed under the tray's floor
            filled = np.where(under, np.minimum(filled, tray["z0"] - .001), filled)
        heights[k] = np.where(outline, filled, np.nan)
        shapes[k] = outline
    # over time: the drape lies still once spread
    present = np.isfinite(heights)
    weight = gaussian_filter1d(present.astype(float), 1., axis=0)
    smooth = gaussian_filter1d(np.nan_to_num(heights), 1., axis=0) / np.maximum(weight, 1e-9)
    heights = np.where(present, smooth, np.nan).astype(np.float16)
    np.savez_compressed(work / "props-drape.npz", heights=heights, origin=lo, cell=CELL,
                        indices=np.asarray(samples["indices"]))
    area = present.sum((1, 2)) * CELL ** 2
    print(f"drape {nx} x {ny} cells of {1000 * CELL:.0f} mm; area {area[0]:.2f} m2 at the start, {np.median(area[-50:]):.2f} m2 "
          f"at the end; top {np.nanmax(heights[0]) * 1000:.0f} mm at the start, median "
          f"{np.nanmedian(heights[-1]) * 1000:.0f} mm at the end", flush=True)
    return {"path": "props-drape.npz", "cell_m": CELL, "origin_m": lo.tolist(), "cells": [int(nx), int(ny)]}


def run_fit(session_dir, work, hands_path, sizes_path, workers=64):
    started = time.time()
    samples = json.loads((work / "samples.json").read_text())
    session = Session(session_dir)
    sizes = json.loads(Path(sizes_path).read_text())
    n = len(samples["indices"])
    CTX.update(session=session, hands=Hands(hands_path), indices=np.asarray(samples["indices"]), sizes=sizes)
    CTX["masks"] = load_masks(work, samples, session)
    print(f"masks loaded in {time.time() - started:.0f} s", flush=True)
    out = {"sizes": sizes}
    with get_context("fork").Pool(workers) as pool:
        # tray: a box lying on the drape; its height above the board once, then x, y, yaw per sample
        size = sizes["tray"]["size_m"]
        rows = dict(pool.starmap(fit_tray, [(k, size, .003) for k in range(n)], chunksize=1))
        rows = {k: r for k, r in rows.items() if r is not None and r[1] < .5}
        best = sorted(rows, key=lambda k: rows[k][1])[:10]
        views = {k: [view(c, k, CTX["masks"][c]["tray"][k], 10 ** 4) for c in CTX["masks"]
                     if CTX["masks"][c]["tray"][k].sum() >= MIN_PX] for k in best}
        z0 = minimize(lambda z: sum(cost(views[k], tray_geometry(size, z[0] / 1000), flat_pose(*rows[k][0])) for k in best),
                      [3.], method="Powell", bounds=[(-5, 40)], options={"xtol": .2}).x[0] / 1000
        first = min(rows)                  # first seen clearly: before, it is still wrapped in the drape
        rows = dict(pool.starmap(fit_tray, [(k, size, z0, rows[k][0] if k in rows else None) for k in range(first, n)],
                                 chunksize=1))
        # gauze and hands cover much of it later on; it lies still, so a looser fit is enough to keep it in place
        rows = {k: r for k, r in rows.items() if r is not None and r[1] < TRAY_LOSS}
        poses = smooth_flat({k: r[0] for k, r in rows.items()}, n)
        out["tray"] = {"size_m": size, "z0_m": z0, "first_index": int(CTX["indices"][first]),
                       "anchors": [{"index": int(CTX["indices"][k]), "center_m": (poses[k, :2] / 1000).tolist(),
                                    "yaw_rad": float(np.radians(poses[k, 2])),
                                    **({"loss": round(rows[k][1], 3)} if k in rows else {})} for k in range(first, n)]}
        print(f"tray {1000 * z0:.1f} mm above the board, posed on {len(rows)} of {n} samples (from {first}, loss median "
              f"{np.median([r[1] for r in rows.values()]):.2f}); moved {np.ptp(poses[first:, 0]):.0f} / "
              f"{np.ptp(poses[first:, 1]):.0f} mm", flush=True)

        # canisters: standing still; fitted once on the first samples, before any lid is lifted
        c_sizes = sizes["canister"]
        ks = list(range(0, min(n, 60), 6))
        views = canister_views(ks)
        start = canister_start(ks, c_sizes["height_m"] / 2)
        model = Cylinders(c_sizes["radius_m"], 0., c_sizes["height_m"], 2)
        r = minimize(lambda q: cost(views, model, q / 1000), start, method="Powell", options={"xtol": .2, "ftol": 1e-5})
        CTX["canisters"] = r.x / 1000
        out["canisters"] = [{"center_m": xy.tolist(), "radius_m": c_sizes["radius_m"], "height_m": c_sizes["height_m"]}
                            for xy in CTX["canisters"].reshape(2, 2)]
        print(f"canisters at {np.round(r.x).tolist()} mm (loss {r.fun:.2f}, {len(views)} views)", flush=True)

        # lids: on their canister unless (almost) no camera finds one there
        states = pool.starmap(lid_states, [(k, CTX["canisters"]) for k in range(n)], chunksize=1)
        on = np.array([s[1] for s in states])
        could = np.array([s[2] for s in states])
        opened = (could >= 2) & (on <= could // 4)
        opened = median_filter(opened.astype(int), size=(5, 1), mode="nearest").astype(bool)
        jobs = []
        for k, _, _, free in states:
            if opened[k].sum() == 1:
                jobs.append((k, int(np.argmax(opened[k])), free))
        fits = {(k, j): r for k, j, r in pool.starmap(lid_work, jobs, chunksize=1) if r is not None and r[2] < .6}
        lids = []
        thickness = sizes["lid"]["thickness_m"]
        for j in range(2):
            closed = np.r_[CTX["canisters"].reshape(2, 2)[j], c_sizes["height_m"] - thickness / 2]
            anchors, axis = [], None
            for k in range(n):
                if (k, j) in fits:
                    position, quat = fits[(k, j)][:2]
                    a = Rotation.from_quat(quat, scalar_first=True).apply([0, 0, 1.])
                    if axis is not None and a @ axis < 0:         # a disc turned over looks the same
                        quat = (Rotation.from_quat(quat, scalar_first=True) * Rotation.from_euler("x", 180, degrees=True)).as_quat(scalar_first=True).tolist()
                        a = -a
                    axis = a
                    anchors.append({"index": int(CTX["indices"][k]), "position_m": position, "quaternion_wxyz": quat,
                                    "on": False, "loss": round(fits[(k, j)][2], 3), "cameras": fits[(k, j)][3]})
                elif not opened[k, j]:
                    anchors.append({"index": int(CTX["indices"][k]), "position_m": closed.tolist(),
                                    "quaternion_wxyz": [1., 0., 0., 0.], "on": True})
            lids.append({"radius_m": sizes["lid"]["radius_m"], "thickness_m": thickness, "anchors": anchors})
            print(f"lid {j}: open on {int(opened[:, j].sum())} samples, fitted on {sum(1 for (k, i) in fits if i == j)}",
                  flush=True)
        out["lids"] = lids
        out["lid_votes"] = {"on": on.tolist(), "could": could.tolist()}
    out["drape"] = drape(session, work, samples, {"first": first, "poses": poses, "size": size, "z0": z0})
    (work / "props.json").write_text(json.dumps(out))
    print(f"-> {work / 'props.json'} in {time.time() - started:.0f} s", flush=True)


# -- 4. quality ------------------------------------------------------------------------------------------------------

def quality_sample(k, props):
    """Per prop on sample k: (IoU, contour mm) of every view with a mask, the projected model against it."""
    index = int(CTX["indices"][k])
    out = {"tray": [], "canisters": [], "lid": []}
    row = next((a for a in props["tray"]["anchors"] if a["index"] == index), None) if props.get("tray") else None
    if row:
        model = Box(props["tray"]["size_m"], props["tray"]["z0_m"])
        pose = flat_pose(1000 * row["center_m"][0], 1000 * row["center_m"][1], np.degrees(row["yaw_rad"]))
        for c, d in CTX["masks"].items():
            if d["tray"][k].sum() >= MIN_PX:
                v = view(c, k, d["tray"][k], 10 ** 4)
                out["tray"].append(v.measure(v.render(model, model.world_vertices(pose)), limit=45.))
    lids = [next((a for a in lid["anchors"] if a["index"] == index), None) for lid in props["lids"]]
    if all(a is not None and a["on"] for a in lids):                 # closed canisters, lids included
        model = Cylinders(props["canisters"][0]["radius_m"], 0., props["canisters"][0]["height_m"], 2)
        xy = np.array([c["center_m"] for c in props["canisters"]]).ravel()
        for c, d in CTX["masks"].items():
            m = d["canister"][k] > 0
            if m.sum() >= MIN_PX:
                v = view(c, k, m, 10 ** 4)
                out["canisters"].append(v.measure(v.render(model, model.world_vertices(xy)), limit=45.))
    held = [(j, a) for j, a in enumerate(lids) if a is not None and not a["on"]]
    if len(held) == 1:
        j, a = held[0]
        _, _, _, free = lid_states(k, np.array([c["center_m"] for c in props["canisters"]]).ravel())
        model = lid_geometry(props["lids"][j]["radius_m"], props["lids"][j]["thickness_m"])
        pose = Pose(np.array(a["position_m"]), Rotation.from_quat(a["quaternion_wxyz"], scalar_first=True), 0.)
        for c, m in free.items():
            v = view(c, k, m)
            out["lid"].append(v.measure(v.render(model, model.world_vertices(pose)), limit=45.))
    return out


def quality(session_dir, work, hands_path, sizes_path, out_path, workers=48):
    """Coverage of every prop and the silhouette agreement of the tray, the closed canisters and the held lids in the
    views with a mask (the views the fit used); the drape's area and height. Written to ``out_path``."""
    samples = json.loads((work / "samples.json").read_text())
    session = Session(session_dir)
    props = json.loads((work / "props.json").read_text())
    n = len(samples["indices"])
    CTX.update(session=session, hands=Hands(hands_path), indices=np.asarray(samples["indices"]),
               sizes=json.loads(Path(sizes_path).read_text()))
    CTX["masks"] = load_masks(work, samples, session)
    with get_context("fork").Pool(workers) as pool:
        rows = pool.starmap(quality_sample, [(k, props) for k in range(n)], chunksize=1)
    result = {"samples": n}
    for name in ("tray", "canisters", "lid"):
        scores = np.array([s for r in rows for s in r[name]]).reshape(-1, 2)
        result[name] = {"views": int(len(scores)), "keyframes": int(sum(1 for r in rows if r[name])),
                        "iou_median": float(np.median(scores[:, 0])) if len(scores) else None,
                        "contour_mm_median": float(np.median(scores[:, 1])) if len(scores) else None}
    result["tray"]["posed_from_s"] = float(np.asarray(samples["times"])[props["tray"]["first_index"]])
    result["tray"]["keyframes_posed"] = len(props["tray"]["anchors"])
    result["tray"]["keyframes_fitted"] = sum(1 for a in props["tray"]["anchors"] if "loss" in a)
    times = np.asarray(samples["times"])
    result["lids"] = []
    for lid in props["lids"]:
        held = [a for a in lid["anchors"] if not a["on"]]
        opened = [k for k in range(n) if not any(a["index"] == int(CTX["indices"][k]) and a["on"] for a in lid["anchors"])]
        result["lids"].append({"open_keyframes": len(opened), "held_poses": len(held),
                               "open_s": [float(times[CTX["indices"][opened[0]]]), float(times[CTX["indices"][opened[-1]]])] if opened else None})
    z = np.load(work / props["drape"]["path"])
    h = z["heights"].astype(float)
    area = np.isfinite(h).sum((1, 2)) * float(z["cell"]) ** 2
    late = h[n // 2:]
    result["drape"] = {"area_m2_start": float(area[0]), "area_m2_end": float(np.median(area[n // 2:])),
                       "top_mm_start": float(np.nanmax(h[0]) * 1000), "height_mm_median_late": float(np.nanmedian(late) * 1000),
                       "height_mm_p90_late": float(np.nanpercentile(late, 90) * 1000)}
    Path(out_path).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def redo_drape(session_dir, work, hands_path):
    """Rebuild only the drape height map, with the tray poses already in ``<work>/props.json``."""
    samples = json.loads((work / "samples.json").read_text())
    session = Session(session_dir)
    props = json.loads((work / "props.json").read_text())
    n = len(samples["indices"])
    indices = np.asarray(samples["indices"])
    CTX.update(session=session, hands=Hands(hands_path), indices=indices)
    CTX["masks"] = load_masks(work, samples, session)
    t = props["tray"]
    poses = np.zeros((n, 3))
    first = int(np.searchsorted(indices, t["first_index"]))
    for a in t["anchors"]:
        k = int(np.searchsorted(indices, a["index"]))
        poses[k] = [1000 * a["center_m"][0], 1000 * a["center_m"][1], np.degrees(a["yaw_rad"])]
    props["drape"] = drape(session, work, samples, {"first": first, "poses": poses, "size": t["size_m"], "z0": t["z0_m"]})
    (work / "props.json").write_text(json.dumps(props))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("masks")
    m.add_argument("work", type=Path)
    m.add_argument("camera")
    m.add_argument("--device", default="cuda:0")
    m = sub.add_parser("measure")
    m.add_argument("session", type=Path)
    m.add_argument("out", type=Path)
    m.add_argument("--device", default="cuda:0")
    m = sub.add_parser("fit")
    m.add_argument("session", type=Path)
    m.add_argument("work", type=Path)
    m.add_argument("hands", type=Path)
    m.add_argument("sizes", type=Path)
    m.add_argument("--workers", type=int, default=64)
    m = sub.add_parser("drape")
    m.add_argument("session", type=Path)
    m.add_argument("work", type=Path)
    m.add_argument("hands", type=Path)
    m = sub.add_parser("quality")
    m.add_argument("session", type=Path)
    m.add_argument("work", type=Path)
    m.add_argument("hands", type=Path)
    m.add_argument("sizes", type=Path)
    m.add_argument("out", type=Path)
    m.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    os.environ.setdefault("TQDM_DISABLE", "1")
    if args.command == "masks":
        masks(args.work, args.camera, args.device)
    elif args.command == "measure":
        cv2.setNumThreads(1)
        measure(args.session, args.out, args.device)
    elif args.command == "fit":
        cv2.setNumThreads(1)
        run_fit(args.session, args.work, args.hands, args.sizes, args.workers)
    elif args.command == "drape":
        redo_drape(args.session, args.work, args.hands)
    elif args.command == "quality":
        cv2.setNumThreads(1)
        quality(args.session, args.work, args.hands, args.sizes, args.out, args.workers)


if __name__ == "__main__":
    main()
