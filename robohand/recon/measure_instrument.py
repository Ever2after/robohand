"""Measure the length of a thin instrument lying still in a take, for modelling a new instrument:
the VLM boxes it in every camera, SAM 3 turns the box into a mask, each mask's principal axis back-projects to a
plane, the pair of planes most cameras agree with gives the 3D axis, and the masks' ends along it give the length.

    python -m robohand.recon.measure_instrument <session> retractor --frame 5 \\
        --description "a thin straight metal rod about 16 cm long with a small bent hook at each end"

Prints the length per camera and their median. Use a frame where the instrument lies unoccluded."""
from __future__ import annotations

import argparse
from itertools import combinations

import av
import cv2
import numpy as np

from .instrument_catalog import SCENE
from .session import Session
from .track_instruments import camera_ray
from .vlm import ask, parse_json


def frame_of(camera, k):
    with av.open(str(camera.video)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i == k:
                return frame.to_ndarray(format="bgr24")
    raise ValueError(f"{camera.name} has no frame {k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session")
    parser.add_argument("label")
    parser.add_argument("--description", required=True)
    parser.add_argument("--sam-text", help="SAM 3 concept text (default: the label)")
    parser.add_argument("--frame", type=int, default=5, help="video frame index in every camera")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    from PIL import Image
    from ..motion.segmentation import Sam3Segmenter
    session = Session(args.session)
    model = Sam3Segmenter("data/models/sam3/sam3.pt", args.device, .2)
    prompt = (f'This image is from {SCENE}. Find the "{args.label}": {args.description}. Return JSON only: a list of '
              f'{{"label": "{args.label}", "bbox_2d": [x1, y1, x2, y2]}} with coordinates normalized to 0-1000.')
    lines = {}
    for name, camera in session.cameras.items():
        if not camera.video.exists():
            continue
        image = frame_of(camera, args.frame)
        s = min(1., 1008 / max(image.shape[:2]))
        small = cv2.resize(image, (round(image.shape[1] * s), round(image.shape[0] * s)), interpolation=cv2.INTER_AREA)
        try:
            boxes = [b for b in parse_json(ask([small], prompt)) if b.get("label") == args.label]
        except (ValueError, KeyError):
            boxes = []
        if not boxes:
            continue
        h, w = small.shape[:2]
        x1, y1, x2, y2 = [v / 1000 for v in boxes[0]["bbox_2d"]]
        with model.torch.inference_mode(), model.torch.autocast("cuda", dtype=model.torch.bfloat16):
            state = model.processor.set_image(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            model.processor.set_text_prompt(args.sam_text or args.label, state)
            out = model.processor.add_geometric_prompt([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], True, state)
            masks = out["masks"].detach().cpu().numpy().reshape(-1, h, w).astype(bool)
        box = np.zeros((h, w), bool)
        box[int(y1 * h):int(y2 * h) + 1, int(x1 * w):int(x2 * w) + 1] = True
        cover = [(m & box).sum() if (m & box).sum() >= .7 * max(m.sum(), 1) else 0 for m in masks]
        if not cover or max(cover) == 0:
            continue
        y, x = np.nonzero(masks[int(np.argmax(cover))])
        xy = np.column_stack((x, y)) / s
        center = xy.mean(0)
        _, v = np.linalg.eigh(np.cov((xy - center).T))
        t = (xy - center) @ v[:, 1]
        lo, hi = np.percentile(t, [.5, 99.5])
        lines[name] = (center + lo * v[:, 1], center + hi * v[:, 1])
    planes = {}
    for name, (a, b) in lines.items():
        o, ra = camera_ray(session.cameras[name], a)
        _, rb = camera_ray(session.cameras[name], b)
        n = np.cross(ra, rb)
        planes[name] = (o, n / np.linalg.norm(n))
    best = None
    for a, b in combinations(planes, 2):
        (ca, na), (cb, nb) = planes[a], planes[b]
        u = np.cross(na, nb)
        if np.linalg.norm(u) < .15:
            continue
        u /= np.linalg.norm(u)
        p = np.linalg.lstsq(np.vstack([na, nb, u]), np.array([na @ ca, nb @ cb, 0.]), rcond=None)[0]
        agree = sum(abs(n @ (p - o)) < .01 and abs(n @ u) < .1 for o, n in planes.values())
        if best is None or agree > best[0]:
            best = (agree, p, u)
    if best is None:
        raise SystemExit("No two cameras see the instrument well enough")
    agree, p, u = best
    lengths = {}
    for name, ends in lines.items():
        ts = []
        for end in ends:
            o, r = camera_ray(session.cameras[name], end)
            A = np.array([[u @ u, -u @ r], [u @ r, -r @ r]])
            t, q = np.linalg.solve(A, np.array([(o - p) @ u, (o - p) @ r]))
            if np.linalg.norm(p + t * u - (o + q * r)) < .02:
                ts.append(t)
        if len(ts) == 2:
            lengths[name] = abs(ts[1] - ts[0])
    print(f"{args.label}: {len(lines)} cameras with a mask, {agree} agree on the axis")
    print("length per camera (m):", {c: round(v, 4) for c, v in lengths.items()})
    if lengths:
        print(f"median length {np.median(list(lengths.values())):.4f} m; axis {np.round(u, 3)} through {np.round(p, 3)}")


if __name__ == "__main__":
    main()
