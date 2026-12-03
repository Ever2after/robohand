"""Per-camera 2D instrument masks over a whole take, with no 3D input and no earlier track.

SAM 3.1 tracks anonymous instrument objects in windows of ``WINDOW`` samples, each prompted with points from its own
mask on the window's first sample. At every window the VLM names what it sees; SAM 3 turns each named box into a
mask, which either votes for the tracked object it lies on or starts a new object. A new object is also tracked
backwards (``follow_back``), since the VLM often misses an instrument while it is held. Which object each
instrument is over time is the most likely explanation of all the votes (``name_objects``), so a few wrong answers
of the VLM do not stick. Which camera's label is right is settled later by the 3D fusion; ``repair`` then adds the
masks a camera still lacks where the other cameras agree on a 3D pose.

    python -m robohand.recon.instrument_masks <work dir> <camera> --device cuda:0

Reads ``<work>/frames/<camera>/<sample>.jpg`` and writes ``<work>/masks/<camera>.npz`` and ``-events.json``."""
from __future__ import annotations

import argparse
import json
from collections import Counter
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from .instrument_catalog import INSTRUMENTS
from .instrument_common import mask_prompt
from .vlm import find_instruments

WINDOW = 16                    # samples per SAM 3.1 session (~2 s at 7.5 fps)
STAY = 3                       # an instrument is carried on only if its mask is in the window's last STAY samples
CLASH = .5                     # two masks sharing this much of the smaller one sit on one object
DUMMY = 16                     # SAM 3.1 multiplex returns nothing for a session's first prompt: a throwaway object


def overlap(a, b):
    return (a & b).sum() / max(1, min(a.sum(), b.sum()))


class Tracker:
    def __init__(self, frames, device, scratch):
        from ..motion.segmentation import Sam31VideoSegmenter, Sam3Segmenter
        self.frames, self.scratch = frames, scratch
        self.video = Sam31VideoSegmenter(Path("data/models/sam3.1/sam3.1_multiplex.pt"), device=device, confidence=.35)
        self.image = Sam3Segmenter("data/models/sam3/sam3.pt", device, .2)
        self.torch = self.video.torch
        first = cv2.imread(str(frames[0]))
        self.shape = first.shape[:2]
        self.min_px = max(30, int(4e-5 * self.shape[0] * self.shape[1]))
        self.offset_px = max(6, round(.01 * max(self.shape)))

    def detect(self, k, wanted):
        """VLM boxes on sample k turned into SAM 3 masks: {name: mask}."""
        from PIL import Image
        bgr = cv2.imread(str(self.frames[k]))
        boxes = find_instruments(bgr, wanted)
        h, w = self.shape
        found = {}
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            state = self.image.processor.set_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            for name, (x1, y1, x2, y2) in boxes.items():
                self.image.processor.reset_all_prompts(state)
                self.image.processor.set_text_prompt(INSTRUMENTS[name].sam_text, state)
                out = self.image.processor.add_geometric_prompt([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], True, state)
                masks = out["masks"].detach().cpu().numpy().reshape(-1, h, w).astype(bool)
                box = np.zeros((h, w), bool)
                box[int(y1 * h):int(y2 * h) + 1, int(x1 * w):int(x2 * w) + 1] = True
                inside = [(m & box).sum() if m.sum() >= self.min_px and (m & box).sum() >= .7 * m.sum() else 0 for m in masks]
                if inside and max(inside) > 0:          # the mask lying in the box that covers most of it
                    found[name] = masks[int(np.argmax(inside))]
        return found

    def segment_box(self, k, name, region):
        """SAM 3 mask of ``name`` inside the box around ``region`` on sample k (the one covering most of it)."""
        from PIL import Image
        ys, xs = np.nonzero(region)
        h, w = self.shape
        pad = .1 * max(np.ptp(xs), np.ptp(ys)) + 4
        x1, y1 = max(0, xs.min() - pad) / w, max(0, ys.min() - pad) / h
        x2, y2 = min(w, xs.max() + pad) / w, min(h, ys.max() + pad) / h
        bgr = cv2.imread(str(self.frames[k]))
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            state = self.image.processor.set_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            self.image.processor.set_text_prompt(INSTRUMENTS[name].sam_text, state)
            out = self.image.processor.add_geometric_prompt([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], True, state)
            masks = out["masks"].detach().cpu().numpy().reshape(-1, h, w).astype(bool)
        cover = [(m & region).sum() if m.sum() >= self.min_px else 0 for m in masks]
        return masks[int(np.argmax(cover))] if cover and max(cover) > 0 else None

    def track(self, samples, prompts):
        """SAM 3.1 masks over ``samples`` (in that order, so a decreasing range tracks backwards) from
        {name: mask on samples[0]}: {name: [mask per sample]}."""
        names, samples = list(prompts), list(samples)
        piece = Path(tempfile.mkdtemp(prefix="window-", dir=self.scratch))
        for j, k in enumerate(samples):
            os.symlink(self.frames[k].resolve(), piece / f"{j:05d}.jpg")
        length = len(samples)
        out = {n: [np.zeros(self.shape, bool) for _ in range(length)] for n in names}
        predictor = self.video.predictor
        try:
            with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
                sid = predictor.handle_request({"type": "start_session", "resource_path": str(piece),
                                                "offload_video_to_cpu": True})["session_id"]
                predictor.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "points": [[.01, .01]],
                                          "point_labels": [1], "obj_id": DUMMY})
                predictor.handle_request({"type": "remove_object", "session_id": sid, "frame_index": 0, "obj_id": DUMMY,
                                          "is_user_action": False})
                owner = {}
                for i, n in enumerate(names, 1):
                    prompt = mask_prompt(prompts[n], offset_px=self.offset_px)
                    if prompt is not None:
                        predictor.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "points": prompt[0],
                                                  "point_labels": prompt[1], "obj_id": i, "output_prob_thresh": .35})
                        owner[i] = n
                state = predictor._get_session(sid)["state"]
                for f in range(length):          # point-only sessions cache outputs only on prompted frames
                    state.get("cached_frame_outputs", {}).setdefault(f, {})
                if owner:
                    for r in predictor.handle_stream_request({
                            "type": "propagate_in_video", "session_id": sid, "propagation_direction": "forward",
                            "start_frame_index": 0, "max_frame_num_to_track": length, "output_prob_thresh": .35}):
                        o = r["outputs"]
                        for i, m in zip(o["out_obj_ids"], o["out_binary_masks"]):
                            if int(i) in owner and r["frame_index"] < length:
                                out[owner[int(i)]][r["frame_index"]] = np.asarray(m, bool)
                predictor.handle_request({"type": "close_session", "session_id": sid})
        finally:
            for p in piece.iterdir():
                p.unlink()
            piece.rmdir()
        return out


VLM_RIGHT = .7                 # chance that a VLM sighting names its instrument right
SWITCH = .05                   # chance per window that an instrument moves off an object that is still tracked
MAX_OBJECTS = 8


def name_objects(ids, present, votes, windows, n, names):
    """Per window {instrument: object}: the most likely sequence of namings (Viterbi). A naming gives each
    instrument at most one of the objects seen in the window. A VLM sighting names its object's instrument with
    probability VLM_RIGHT, any other instrument otherwise, and a sighting on an unnamed object is a mistake (it
    showed something else) with the same odds as a wrong name; an instrument leaves an object that is still tracked
    with probability SWITCH per window. So a name moves only when several sightings say so, one object's sightings
    count for the others too (an object that is surely the forceps rules the forceps out elsewhere), and an
    instrument the VLM stops naming (one lying still) keeps its object."""
    from itertools import product
    T = len(names)
    hit, miss, guess, leave = (np.log(VLM_RIGHT), np.log((1 - VLM_RIGHT) / max(T - 1, 1)), np.log((1 - VLM_RIGHT) / T),
                               np.log(SWITCH))
    states, scores, backs = [], [], []
    for w, a in enumerate(windows):
        b = min(a + WINDOW, n - 1)
        seen = [o for o in ids if any((o, k) in present for k in range(a, b + 1))]
        S = np.array([s for s in product(seen + [-1], repeat=T) if len({o for o in s if o >= 0}) == sum(o >= 0 for o in s)])
        e = np.zeros(len(S))
        for (o, v), c in votes.items():
            for x, count in (c.items() if v == w else ()):
                if x in names:
                    named = (S == o).any(1)
                    e += count * np.where(S[:, names.index(x)] == o, hit, np.where(named, miss, guess))
        if states:
            P = states[-1]
            left = (P[:, None, :] != S[None, :, :]) & np.isin(P, seen)[:, None, :]
            total = scores[-1][:, None] + leave * left.sum(2)
            backs.append(total.argmax(0))
            e += total.max(0)
        states.append(S)
        scores.append(e)
    pick = [int(scores[-1].argmax())]
    for back in reversed(backs):
        pick.append(int(back[pick[-1]]))
    pick.reverse()
    return [{names[t]: int(o) for t, o in enumerate(S[i]) if o >= 0} for S, i in zip(states, pick)]


def follow_back(tracker, history, o, a, m):
    """An object first seen on sample ``a`` was likely there before (an instrument the VLM missed while it was
    held): track it backwards window by window, on the same terms as forwards, until SAM loses it or it runs
    into an object already tracked there."""
    unpack = lambda q: np.unpackbits(q, axis=-1, count=tracker.shape[1]).astype(bool)
    while a > 0:
        lo = max(0, a - WINDOW)
        seq = tracker.track(range(a, lo - 1, -1), {o: m})[o]
        kept = []
        for j, mk in enumerate(seq[1:], 1):
            k = a - j
            if mk.sum() < tracker.min_px:
                continue
            if any(q == k and p != o and overlap(mk, unpack(packed)) >= CLASH for (p, q), packed in history.items()):
                return
            history[(o, k)] = np.packbits(mk, axis=-1)
            kept.append(k)
        if not all(k in kept for k in range(lo, lo + STAY)):
            return
        a, m = lo, seq[-1]


def run(work, camera, device, names=None):
    """Track anonymous instrument objects; name each by the VLM votes it collected around each time."""
    names = list(names or INSTRUMENTS)
    frames = sorted((work / "frames" / camera).glob("*.jpg"))
    tracker = Tracker(frames, device, work)
    n = len(frames)
    windows = list(range(0, n - 1, WINDOW))
    objects, history, votes = {}, {}, {}      # live masks; (object, sample) -> packed mask; (object, window) -> Counter
    events, next_id, started = [], 1, time.time()
    for w, a in enumerate(windows):
        b = min(a + WINDOW, n - 1)
        # Every window the VLM names what it sees: a sighting on a tracked object is a vote for that object's
        # name, a sighting elsewhere starts a new object.
        found = tracker.detect(a, names)
        events.append((a, "vlm", sorted(found)))
        for label, m in found.items():
            hits = sorted(((overlap(m, c), o) for o, c in objects.items() if overlap(m, c) >= CLASH), reverse=True)
            if hits:
                votes.setdefault((hits[0][1], w), Counter())[label] += 1
            elif len(objects) < MAX_OBJECTS:
                objects[next_id] = m
                votes.setdefault((next_id, w), Counter())[label] += 1
                follow_back(tracker, history, next_id, a, m)
                next_id += 1
        if not objects:
            continue
        for o, seq in tracker.track(range(a, b + 1), objects).items():
            for j, m in enumerate(seq):
                history[(o, a + j)] = np.packbits(m, axis=-1)
        live = {}
        for o in objects:
            recent = [(o, k) in history and np.unpackbits(history[(o, k)], axis=-1, count=tracker.shape[1]).sum()
                      >= tracker.min_px for k in range(max(a, b - STAY + 1), b + 1)]
            if all(recent):
                live[o] = np.unpackbits(history[(o, b)], axis=-1, count=tracker.shape[1]).astype(bool)
            else:
                events.append((b, "lost", o))
        for o in sorted(live, reverse=True):          # two objects on one instrument: the younger joins the older
            older = [p for p in live if p < o and overlap(live[o], live[p]) >= CLASH]
            if older:
                for (q, v), c in list(votes.items()):
                    if q == o:
                        votes.setdefault((older[0], v), Counter()).update(c)
                live.pop(o)
                events.append((b, "merged", [o, older[0]]))
        objects = live
    # every tracked object, named or not: the naming reads them back and the fusion's identity check uses them
    ids = sorted({o for o, _ in history})
    packed = np.zeros((len(ids), n, tracker.shape[0], (tracker.shape[1] + 7) // 8), np.uint8)
    for (o, k), m in history.items():
        packed[ids.index(o), k] = m
    (work / "objects").mkdir(exist_ok=True)
    np.savez_compressed(work / "objects" / f"{camera}.npz", masks=packed, ids=np.array(ids), shape=np.array(tracker.shape))
    (work / "masks").mkdir(exist_ok=True)
    (work / "masks" / f"{camera}-events.json").write_text(json.dumps(
        {"events": events, "votes": [[o, w, dict(c)] for (o, w), c in votes.items()]}))
    rename(work, camera, names)
    print(f"{camera}: {n} samples in {time.time() - started:.0f} s; {next_id - 1} objects, "
          f"{sum(e[1] == 'lost' for e in events)} losses, {sum(e[1] == 'merged' for e in events)} merges", flush=True)


def rename(work, camera, names):
    """Name the saved objects from their VLM votes and write ``masks/<camera>.npz`` (no SAM run)."""
    z = np.load(work / "objects" / f"{camera}.npz")
    events = json.loads((work / "masks" / f"{camera}-events.json").read_text())
    ids, packed, shape = [int(o) for o in z["ids"]], z["masks"], tuple(z["shape"])
    n = packed.shape[1]
    windows = list(range(0, n - 1, WINDOW))
    present = {(o, k) for i, o in enumerate(ids) for k in range(n) if packed[i, k].any()}
    votes = {(o, w): Counter(c) for o, w, c in events["votes"]}
    labels = name_objects(ids, present, votes, windows, n, names)
    masks = np.zeros((n, len(names)) + shape[:1] + (packed.shape[-1],), np.uint8)
    for w, a in enumerate(windows):
        for label, o in labels[w].items():
            b = min(a + WINDOW, n - 1)
            masks[a:b + 1, names.index(label)] = packed[ids.index(o), a:b + 1]
    np.savez_compressed(work / "masks" / f"{camera}.npz", masks=masks, shape=np.array(shape), tools=np.array(names))
    events["labels"] = labels
    (work / "masks" / f"{camera}-events.json").write_text(json.dumps(events))


REPAIR_SUPPORT = 3              # other cameras that must agree on a fused pose before it may prompt this camera
REPAIR_MISS = .2                # a mask overlapping the fused projection less than this (IoU) does not show it


def repair(work, camera, device, session_dir, hands_path):
    """Add masks this camera lacks: where the fused 3D pose (``tracks-a.json``, fitted on other cameras) projects
    into the camera but its relabelled mask (``masks-fused``) does not cover it for most of a window, SAM 3
    segments the projected box on the first such sample, the result is kept if it matches the projection, and
    SAM 3.1 tracks it to the window's end. Writes ``masks-repaired``."""
    from .session import Session
    from .tool_silhouettes import instrument_geometry, pose_at
    from .instrument_common import Hands
    samples = json.loads((work / "samples.json").read_text())
    tracks = json.loads((work / "tracks-a.json").read_text())
    z = np.load(work / "masks-fused" / f"{camera}.npz")
    names, shape = [str(t) for t in z["tools"]], tuple(z["shape"])
    masks = np.unpackbits(z["masks"], axis=-1, count=shape[1]).astype(bool)
    cam = Session(session_dir).cameras[camera]
    cam.offset = samples["camera_offsets"][camera]
    scale = samples["cameras"][camera]["scale"]
    origin = np.asarray(samples["cameras"][camera].get("roi", [0, 0])[:2], float)
    hands = Hands(hands_path)
    crop = {"origin": list(origin), "scale": [scale, scale]}
    frames = sorted((work / "frames" / camera).glob("*.jpg"))
    tracker = Tracker(frames, device, work)
    indices = samples["indices"]
    events, started = [], time.time()
    for x in names:
        model = instrument_geometry(x, INSTRUMENTS[x].length_m)
        rows = {r["index"]: r for r in tracks["tools"][x]["anchors"] if r.get("source") == "silhouette"
                and len([c for c in r.get("cameras", []) if c != camera]) >= REPAIR_SUPPORT}
        for a in range(0, len(frames) - 1, WINDOW):
            b = min(a + WINDOW, len(frames) - 1)
            projected = {}
            for k in range(a, b + 1):
                if indices[k] in rows:
                    pose = pose_at([rows[indices[k]]], indices[k], 0)
                    projected[k] = model.silhouette(cam, model.world_vertices(pose), origin, np.array([scale] * 2), shape)
            if len(projected) < WINDOW // 2:
                continue
            shown = [(masks[k, names.index(x)] & p).sum() >= REPAIR_MISS * (masks[k, names.index(x)] | p).sum()
                     for k, p in projected.items() if p.sum() >= tracker.min_px]
            if not shown or sum(shown) >= len(shown) / 2:
                continue
            for k0, p in projected.items():
                visible = p & ~hands.mask(cam, crop, indices[k0], shape)
                if visible.sum() < tracker.min_px:
                    continue
                got = tracker.segment_box(k0, x, visible)
                if got is None or (got & p).sum() < .5 * got.sum() or not .25 <= got.sum() / visible.sum() <= 4:
                    events.append((k0, "repair-rejected", x))
                    continue
                for j, m in enumerate(tracker.track(range(k0, b + 1), {x: got})[x]):
                    masks[k0 + j, names.index(x)] = m
                events.append((k0, "repaired", x))
                break
    out = work / "masks-repaired"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{camera}.npz", masks=np.packbits(masks, axis=-1), shape=np.array(shape), tools=np.array(names))
    (out / f"{camera}-events.json").write_text(json.dumps(events))
    print(f"{camera}: repaired {sum(e[1] == 'repaired' for e in events)} windows, rejected "
          f"{sum(e[1] == 'repair-rejected' for e in events)} prompts in {time.time() - started:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path)
    parser.add_argument("camera")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tools", nargs="+", choices=list(INSTRUMENTS))
    parser.add_argument("--repair", nargs=2, metavar=("SESSION", "HANDS"), help="run the repair pass instead")
    parser.add_argument("--rename", action="store_true", help="only rename the saved objects from their votes")
    args = parser.parse_args()
    os.environ.setdefault("TQDM_DISABLE", "1")
    if args.rename:
        rename(args.work, args.camera, list(args.tools or INSTRUMENTS))
    elif args.repair:
        repair(args.work, args.camera, args.device, Path(args.repair[0]), Path(args.repair[1]))
    else:
        run(args.work, args.camera, args.device, args.tools)


if __name__ == "__main__":
    main()
