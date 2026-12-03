"""Track needle-holder and hand masks on synchronized seven-view RGB frames."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from ..motion.segmentation import Sam31VideoSegmenter


def mask_prompt(mask, offset_px=11):
    """Select interior positives along the visible tool and background negatives ``offset_px`` to either side."""
    y, x = np.nonzero(mask)
    if len(x) < 40:
        return None
    xy = np.column_stack((x, y))
    center = xy.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(xy.T))
    along = (xy - center) @ axes[:, 1]
    lo, hi = np.percentile(along, [10, 90])
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    positives = [xy[np.argmax(distance[y, x] - .65 * np.abs(along - target))]
                 for target in np.linspace(lo, hi, 4)]
    negative = []
    for point in positives[::2]:
        for sign in (-1, 1):
            p = np.rint(point + sign * offset_px * axes[:, 0]).astype(int)
            if (0 <= p).all() and (p < mask.shape[::-1]).all() and not mask[p[1], p[0]]:
                negative.append(p)
    return ((np.asarray(positives + negative) / mask.shape[::-1]).tolist(),
            [1] * len(positives) + [0] * len(negative))


def mask_predictions(model, folder, batches, curated, reviewed, hand_path=None):
    tools = {}
    hands = {}
    for frames in batches:
        first_frame = frames[0]
        first = cv2.imread(str(folder / f"{first_frame:04}.jpg"))
        if first is None:
            raise FileNotFoundError(f"Missing first frame {first_frame} in {folder}")
        shape = first.shape[:2]
        with tempfile.TemporaryDirectory(prefix="tool-motion-") as dirname:
            chunk = Path(dirname)
            for ordinal, index in enumerate(frames):
                (chunk / f"{ordinal:06}.jpg").symlink_to((folder / f"{index:04}.jpg").resolve())
            prompts = {}
            for sample, index in enumerate(frames):
                if index in reviewed:
                    mask = np.zeros(shape, np.uint8)
                    cv2.fillPoly(mask, [np.asarray(p, np.int32) for p in reviewed[index]], 1)
                else:
                    mask = curated.get(index)
                if mask is not None and (prompt := mask_prompt(mask)):
                    prompts[sample] = prompt
            if prompts:
                for sample, mask in model.track_points(chunk, prompts, len(frames), threshold=.35):
                    if 0 <= sample < len(frames):
                        tools[f"{frames[sample]:04}"] = mask.astype(np.uint8)
            if hand_path is None:
                target = {"id": "hands", "prompt": "human hand", "multiple": True}
                for sample, mask, _ in model.video(chunk, target, len(frames)):
                    if mask is not None and 0 <= sample < len(frames):
                        hands[f"{frames[sample]:04}"] = mask.astype(np.uint8)
    if hand_path is not None:
        with np.load(hand_path, allow_pickle=False) as stored:
            hands = dict(stored.items())
    return tools, hands


def metal_mask(mask, image):
    """Remove warm silicone and skin leakage from an instrument proposal."""
    blue, green, red = image.astype(np.int16).transpose(2, 0, 1)
    selected = mask.astype(bool) & ~((red - blue > 25) & (red - green > 7))
    _, labels, components, _ = cv2.connectedComponentsWithStats(selected.astype(np.uint8))
    keep = components[:, cv2.CC_STAT_AREA] >= 13
    keep[0] = False
    selected = keep[labels].astype(np.uint8)
    if not 45 <= selected.sum() <= 3600:
        return None
    radius = cv2.distanceTransform(selected, cv2.DIST_L2, 3).max()
    return selected if radius <= 13 else None


def filter_predictions(folder, predictions, curated, reviewed, holdout, visible_ranges=None):
    tools = {}
    for index in sorted(set(predictions) | set(reviewed)):
        if visible_ranges is not None and not any(lo <= index <= hi for lo, hi in visible_ranges):
            continue
        label = f"{index:04}"
        image = cv2.imread(str(folder / f"{label}.jpg"))
        if index in reviewed:
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.asarray(p, np.int32) for p in reviewed[index]], 1)
        elif index in curated:
            mask = curated[index]
        elif holdout:
            # A held-out comparison totals independently checked masks only.
            mask = None
        else:
            mask = metal_mask(predictions[index], image)
        if mask is not None:
            tools[label] = mask
    return tools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--seed-masks", type=Path, help="Existing reviewed masks to use as prompts")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--predictions", type=Path, help="Filter existing SAM masks instead of running inference")
    parser.add_argument("--holdout", nargs="*", default=[])
    parser.add_argument("--visible-ranges", type=Path, help="Reviewed intervals with visible instruments by camera")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cameras", nargs="+", required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    layout = json.loads((args.frames / "layout.json").read_text())
    batches = layout.get("tracking_batches") or [layout["sampled_indices"]]
    review = json.loads(args.review.read_text()) if args.review else {}
    visibility = json.loads(args.visible_ranges.read_text()) if args.visible_ranges else {}
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None and args.predictions is None:
        parser.error("Provide --checkpoint or --predictions")
    model = None if args.predictions else Sam31VideoSegmenter(args.checkpoint, device=args.device, confidence=.35)
    for camera in args.cameras:
        curated = {}
        if args.seed_masks is not None:
            source = args.seed_masks / f"{camera}-needle_holder.npz"
            with np.load(source, allow_pickle=False) as data:
                curated = {int(k): m for k, m in data.items()}
        hands_path = args.out / f"{camera}-hands.npz"
        reviewed = {int(k): v for k, v in review.get(camera, {}).items()}
        if args.predictions:
            with np.load(args.predictions / f"{camera}-needle_holder.npz", allow_pickle=False) as data:
                predictions = {int(k): m for k, m in data.items()}
            tools = filter_predictions(args.frames / camera, predictions, curated, reviewed,
                                       camera in args.holdout, visibility.get(camera))
            with np.load(args.predictions / f"{camera}-hands.npz", allow_pickle=False) as data:
                hands = dict(data.items())
        else:
            tools, hands = mask_predictions(model, args.frames / camera, batches, curated, reviewed,
                                            hands_path if hands_path.exists() else None)
        np.savez_compressed(args.out / f"{camera}-needle_holder.npz", **tools)
        if not hands_path.exists():
            np.savez_compressed(hands_path, **hands)
        print(f"{camera}: {len(tools)} instrument and {len(hands)} hand masks", flush=True)


if __name__ == "__main__":
    main()
