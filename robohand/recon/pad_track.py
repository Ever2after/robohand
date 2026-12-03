"""Pose of the silicone suture pad over a take, from the same sampled frames as the instruments.

1. masks  per camera and sample: SAM 3 finds the pad by text, with a box around its last mask as an example.
2. fit    the pad is a box lying on the board, so each sample's pose is x, y and yaw. They are fitted to all the
          cameras' masks with the hands (MANO) left out, from the best of a few yaw starts. Its size and height are
          fitted once per take, on the samples where most of it is seen.
3. smooth a running median, then a Gaussian, over samples: the pad lies still and is pushed or turned by hand now
          and then.

    python -m robohand.recon.pad_track <work> <camera> --device cuda:0          (masks, one camera)
    python -m robohand.recon.pad_track <work> --fit <session> <hands>           (poses, all cameras)

Writes ``<work>/pad/<camera>.npz`` and ``<work>/pad.json``; ``instrument_fusion`` puts the poses in the tracks. A
take without the pad (seen by fewer than MIN_CAMERAS cameras on most samples) gets ``{"absent": true}``."""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .session import Session
from .tool_silhouettes import InstrumentGeometry, MaskView, Pose, cost
from .track_instruments import Hands, camera_ray

TEXT = ("orange rubber block", "salmon colored rectangle")    # "silicone pad" finds nothing
FIND_SCORE = .4
LOST_IOU = .2         # a mask overlapping the last one less than this is not trusted to follow it
DOWN = 4                  # masks are compared at a quarter of the stored frame size: the pad is large
MIN_PX = 40               # of a quarter-size mask
MIN_CAMERAS = 2
SIZE_M, TOP_M = (.154, .081), .0115       # the pad and its tray (sim/scene.PadSpec) before they are fitted
SIZE_SAMPLES = 12
MEDIAN, SIGMA = 5, 1.     # samples
CTX = {}


class Finder:
    """SAM 3 masks of the pad by text, one sample at a time. Tracking it with SAM 3.1 instead spread the mask over
    the clear tray under the pad and then the board within a few windows."""

    def __init__(self, frames, device):
        from ..motion.segmentation import Sam3Segmenter
        self.frames = frames
        self.sam = Sam3Segmenter("data/models/sam3/sam3.pt", device, .2)
        self.torch = self.sam.torch
        self.shape = cv2.imread(str(frames[0])).shape[:2]
        self.min_px = max(30, int(4e-5 * self.shape[0] * self.shape[1]))

    def __call__(self, k, previous=None):
        """The pad on sample k: with ``previous`` (its last mask), the mask that overlaps it most of those found with
        a box around it as well; without, the best scored of at least FIND_SCORE. None if there is none."""
        from PIL import Image
        bgr = cv2.imread(str(self.frames[k]))
        h, w = self.shape
        found = []
        processor = self.sam.processor
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            state = processor.set_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            for text in TEXT:
                processor.reset_all_prompts(state)
                out = processor.set_text_prompt(text, state)
                if previous is not None:
                    ys, xs = np.nonzero(previous)
                    pad = .1 * max(np.ptp(xs), np.ptp(ys)) + 4
                    x1, y1, x2, y2 = max(0, xs.min() - pad) / w, max(0, ys.min() - pad) / h, \
                        min(w, xs.max() + pad) / w, min(h, ys.max() + pad) / h
                    out = processor.add_geometric_prompt([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], True, state)
                masks = out["masks"].detach().cpu().numpy().reshape(-1, h, w).astype(bool)
                found += [(m, s) for m, s in zip(masks, out["scores"].detach().float().cpu().numpy().ravel())
                          if m.sum() >= self.min_px]
        if previous is not None:
            found = [(overlap_iou(m, previous), m) for m, _ in found]
        else:
            found = [(s, m) for m, s in found if s >= FIND_SCORE]
        return max(found, key=lambda f: f[0])[1] if found else None


def overlap_iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def masks(work, camera, device):
    frames = sorted((work / "frames" / camera).glob("*.jpg"))
    find = Finder(frames, device)
    n, started = len(frames), time.time()
    out = np.zeros((n,) + find.shape, bool)
    previous, first = None, None
    for k in range(n):
        m = find(k, previous)
        if m is not None and previous is not None and overlap_iou(m, previous) < LOST_IOU:
            m = find(k)                         # far from where it was: start afresh from the text alone
        if m is not None:
            out[k], previous = m, m
            first = k if first is None else first
    (work / "pad").mkdir(exist_ok=True)
    np.savez_compressed(work / "pad" / f"{camera}.npz", masks=np.packbits(out, axis=-1), shape=np.array(find.shape))
    print(f"{camera}: pad from sample {first}, on {int((out.sum((1, 2)) >= find.min_px).sum())} of {n} samples "
          f"in {time.time() - started:.0f} s", flush=True)


def geometry(size, top):
    return InstrumentGeometry(f'<mujoco><worldbody><body name="pad"><freejoint/><geom type="box" pos="0 0 {top / 2}" '
                              f'size="{size[0] / 2} {size[1] / 2} {top / 2}"/></body></worldbody></mujoco>')


def pose(p):
    """x, y (mm) and yaw (degrees) on the board -> Pose."""
    return Pose(np.array([p[0] / 1000, p[1] / 1000, 0.]), Rotation.from_euler("z", p[2], degrees=True), 0.)


def views(k):
    """MaskViews of sample k (quarter size, hands left out) and the board points under each mask's centre."""
    out, centres = [], []
    index = int(CTX["indices"][k])
    for c, d in CTX["masks"].items():
        m = np.unpackbits(d["packed"][k], axis=-1, count=d["shape"][1]).astype(np.uint8)
        small = cv2.resize(m, (d["shape"][1] // DOWN, d["shape"][0] // DOWN), interpolation=cv2.INTER_AREA) > 0
        if small.sum() < MIN_PX:
            continue
        camera = CTX["session"].cameras[c]
        crop = {"origin": list(d["origin"]), "scale": [d["scale"] / DOWN] * 2, "padding_px": 10 ** 4}
        out.append(MaskView(camera, crop, small, CTX["hands"].mask(camera, crop, index, small.shape)))
        ys, xs = np.nonzero(small)
        centre, direction = camera_ray(camera, np.array([xs.mean(), ys.mean()]) * DOWN / d["scale"] + d["origin"])
        if direction[2] < 0:
            centres.append(centre + direction * (CTX["top"] - centre[2]) / direction[2])
    return out, centres


def fit(k, size=None, top=None, start=None):
    """Best (x mm, y mm, yaw deg), loss and camera count of sample k, or None where too few cameras see the pad."""
    vs, centres = views(k)
    if len(vs) < MIN_CAMERAS or not centres:
        return k, None
    model = geometry(size or CTX["size"], top or CTX["top"])
    loss = lambda p: cost(vs, model, pose(p))
    if start is None:
        x, y = 1000 * np.median(centres, axis=0)[:2]
        starts = sorted(((loss(p), p) for p in ([x, y, a] for a in range(0, 180, 15))), key=lambda s: s[0])[:2]
    else:
        starts = [(loss(start), start)]
    best = min((minimize(loss, p, method="Powell", options={"xtol": .2, "ftol": 1e-4}) for _, p in starts),
               key=lambda r: r.fun)
    return k, (best.x.tolist(), float(best.fun), len(vs))


def fit_size(pool, ks):
    """Size and height of the pad (into CTX) from the samples ``ks``, alternating with their poses. The workers keep
    the CTX they were forked with, so the size goes to them as arguments."""
    poses = dict(pool.map(fit, ks))
    ks = [k for k in ks if poses[k] is not None]
    seen = {k: views(k)[0] for k in ks}
    for _ in range(2):
        def total(p):
            model = geometry(p[:2] / 1000, p[2] / 1000)
            return sum(cost(seen[k], model, pose(poses[k][0])) for k in ks)
        p = minimize(total, [1000 * CTX["size"][0], 1000 * CTX["size"][1], 1000 * CTX["top"]], method="Powell",
                     bounds=[(110, 230), (60, 130), (4, 30)], options={"xtol": .5, "ftol": 1e-4}).x
        CTX["size"], CTX["top"] = (p[0] / 1000, p[1] / 1000), p[2] / 1000
        poses = dict(pool.starmap(fit, [(k, CTX["size"], CTX["top"], poses[k][0]) for k in ks]))


def smooth(rows, n):
    """Running median, then Gaussian, of x, y and yaw (unwrapped modulo 180 degrees) over all n samples; samples
    without a pose take their neighbours' interpolation."""
    ks = np.array(sorted(rows))
    p = np.array([rows[k][0] for k in ks], float)
    p[:, 2] = np.degrees(np.unwrap(np.radians(p[:, 2]), period=np.pi))
    full = np.column_stack([np.interp(np.arange(n), ks, p[:, i]) for i in range(3)])
    full = median_filter(full, size=(MEDIAN, 1), mode="nearest")
    return gaussian_filter1d(full, SIGMA, axis=0, mode="nearest")


def run_fit(session_dir, work, hands_path, workers=64):
    started = time.time()
    samples = json.loads((work / "samples.json").read_text())
    session = Session(session_dir)
    found = {}
    for path in sorted((work / "pad").glob("*.npz")):
        z = np.load(path)
        info = samples["cameras"][path.stem]
        session.cameras[path.stem].offset = samples["camera_offsets"][path.stem]
        found[path.stem] = dict(packed=z["masks"], shape=tuple(z["shape"]), scale=info["scale"],
                                origin=np.asarray(info["roi"][:2], float))
    n = len(samples["indices"])
    CTX.update(session=session, masks=found, hands=Hands(hands_path), indices=np.asarray(samples["indices"]),
               size=SIZE_M, top=TOP_M)
    seen = np.array([sum(np.unpackbits(d["packed"][k], axis=-1).sum() >= MIN_PX * DOWN ** 2 for d in found.values())
                     for k in range(n)])
    if (seen >= MIN_CAMERAS).mean() < .5:
        (work / "pad.json").write_text(json.dumps({"absent": True}))
        print(f"pad seen by {MIN_CAMERAS}+ cameras on {(seen >= MIN_CAMERAS).sum()} of {n} samples: absent", flush=True)
        return
    area = np.array([sum(np.unpackbits(d["packed"][k], axis=-1).sum() for d in found.values()) for k in range(n)])
    ks = sorted(set(int(k) for k in np.argsort(-area)[:4 * SIZE_SAMPLES:4]))  # well seen, not all in one moment
    with get_context("fork").Pool(workers) as pool:
        fit_size(pool, ks)
        rows = {k: r for k, r in pool.starmap(fit, [(k, CTX["size"], CTX["top"]) for k in range(n)], chunksize=1)
                if r is not None}
    poses = smooth(rows, n)
    anchors = [{"index": int(CTX["indices"][k]), "center_m": (poses[k, :2] / 1000).tolist(),
                "yaw_rad": float(np.radians(poses[k, 2])), **({"loss": round(rows[k][1], 3), "cameras": rows[k][2]}
                                                              if k in rows else {})} for k in range(n)]
    middle = np.median(poses, axis=0)
    out = {"center_m": (middle[:2] / 1000).tolist(), "yaw_rad": float(np.radians(middle[2])), "top_m": CTX["top"],
           "size_m": list(CTX["size"]), "anchors": anchors}
    (work / "pad.json").write_text(json.dumps(out))
    print(f"pad {1000 * CTX['size'][0]:.0f} x {1000 * CTX['size'][1]:.0f} mm, top {1000 * CTX['top']:.1f} mm; fitted on "
          f"{len(rows)} of {n} samples (loss median {np.median([r[1] for r in rows.values()]):.2f}); moved "
          f"{np.ptp(poses[:, 0]):.0f} / {np.ptp(poses[:, 1]):.0f} mm, turned {np.ptp(poses[:, 2]):.0f} deg "
          f"over the take; {time.time() - started:.0f} s", flush=True)


def load(work):
    """``<work>/pad.json`` (the fitted poses, or ``{"absent": true}``), or None where the pad was not fitted."""
    path = Path(work) / "pad.json"
    return json.loads(path.read_text()) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path)
    parser.add_argument("camera", nargs="?")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fit", nargs=2, metavar=("SESSION", "HANDS"), help="fit the poses from all cameras' masks")
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    os.environ.setdefault("TQDM_DISABLE", "1")
    if args.fit:
        cv2.setNumThreads(1)
        run_fit(Path(args.fit[0]), args.work, Path(args.fit[1]), args.workers)
    else:
        masks(args.work, args.camera, args.device)


if __name__ == "__main__":
    main()
