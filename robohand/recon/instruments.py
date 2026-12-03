"""Automatic instrument tracking for one recorded take, end to end and with no manual input:

1. hands    WiLoR 2D per camera -> triangulation -> MANO fit -> smoothing (skipped when the MANO file exists)
2. frames   every ``--step``-th sample of the hand timeline, per camera: the region the hands and the board cover
            over the take, downscaled to SIDE px
3. masks    per camera: SAM 3.1 tracking started and repaired by VLM boxes (``instrument_masks``)
   pad      per camera: the silicone pad by SAM 3 text; its pose on the board per sample (``pad_track``)
4. fusion   multi-view 3D fit, temporal linking and identity check (``instrument_fusion``); then the masks a
            camera lacks where the other cameras agree are added (``instrument_masks --repair``) and fused again
5. smooth   symmetric Gaussian on the poses, SMOOTH samples wide (``smooth_tools``); ``--render`` adds the
            four-webcam replay

    python -m robohand.recon.instruments <session> <work dir> --gpus 0 4 [--render out.mp4]

Needs the VLM server of ``robohand.recon.vlm`` running."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

from .session import Session, iter_frames
from .instrument_catalog import TASKS
from .vlm import URL

SIDE = 1008                     # SAM's input side; frames are stored at this size
ROI_MARGIN = .06                # of the image size, around the hands' and the board's extent
SMOOTH = .6                     # Gaussian sigma in samples: one sample's error spreads over its neighbours
MANO = Path("data/models/wilor/mano_data/mano/MANO_RIGHT.pkl")
PY = sys.executable


def child_env(**extra):
    """The environment of a step run as a child process: this one, with the repository importable and no progress
    bars."""
    return dict(os.environ, PYTHONPATH=os.environ.get("PYTHONPATH", "."), TQDM_DISABLE="1", **extra)


def sh(*args, gpu=None):
    env = child_env() if gpu is None else child_env(CUDA_VISIBLE_DEVICES=str(gpu))
    subprocess.run([PY, "-m", *map(str, args)], check=True, env=env)


def hands(session, gpu):
    out = session / "recon" / "hands3d_wilor_mano_smoothed.npz"
    if out.exists():
        return out
    sh("robohand.recon.wilor", session, "--source", "third_party/WiLoR", "--assets", "data/models/wilor", "--device", "cuda", gpu=gpu)
    sh("robohand.recon.hands3d", session, "--source", "wilor")
    sh("robohand.recon.mano_fit", session, "--mano-model", MANO, "--device", "cuda", gpu=gpu)
    sh("robohand.recon.smooth_mano", session / "recon" / "hands3d_wilor_mano.npz", "--mano-model", MANO, "--out", out,
       "--device", "cuda", gpu=gpu)
    return out


def region(camera, points):
    """The image box where instruments can appear: hands over the whole take plus the board, with a margin."""
    uv = camera.project(points[camera.to_camera(points)[:, 2] > .05])
    inside = (uv >= 0).all(1) & (uv < [camera.width, camera.height]).all(1)
    lo, hi = np.percentile(uv[inside], [.5, 99.5], axis=0) if inside.sum() > 100 else ((0, 0), (camera.width, camera.height))
    margin = ROI_MARGIN * max(camera.width, camera.height)
    x0, y0 = np.maximum(np.floor(np.asarray(lo) - margin), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(np.asarray(hi) + margin), [camera.width, camera.height]).astype(int)
    return [int(x0), int(y0), int(x1), int(y1)]


def frames(session_dir, work, hands_path, step):
    """Every camera's instrument region (``region``) on every ``step``-th sample of the hand timeline, downscaled to
    SIDE px."""
    if (work / "samples.json").exists():
        return
    with np.load(hands_path) as file:
        times, cameras, offsets = file["times"], [str(c) for c in file["cameras"]], file["offsets"]
        vertices = file["mano_vertices"].reshape(-1, 3)
    session = Session(session_dir)
    bx, by = session.calibration["board"]["size_m"]
    points = np.vstack([vertices[np.isfinite(vertices).all(1)][::20],
                        [[x, y, 0.] for x in (0., bx) for y in (-by, 0.)]])
    indices = list(range(0, len(times), step))
    info = {}

    def extract(name):
        camera = session.cameras[name]
        camera.offset = float(offsets[cameras.index(name)])
        wanted = {}
        for k, frame in enumerate(camera.frames[camera.frames_at(times[indices])]):
            wanted.setdefault(int(frame), []).append(k)
        folder = work / "frames" / name
        folder.mkdir(parents=True, exist_ok=True)
        x0, y0, x1, y1 = roi = region(camera, points)
        scale = min(1., SIDE / max(x1 - x0, y1 - y0))
        size = (round((x1 - x0) * scale), round((y1 - y0) * scale))
        written = 0
        for frame, image in iter_frames(camera, wanted):
            small = cv2.resize(image[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
            for k in wanted[frame]:
                cv2.imwrite(str(folder / f"{k:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
                written += 1
        if written != len(indices):
            raise OSError(f"{name}: decoded {written} of {len(indices)} samples")
        info[name] = {"roi": roi, "scale": scale, "width": size[0], "height": size[1]}

    with ThreadPoolExecutor(len(cameras)) as pool:
        list(pool.map(extract, cameras))
    (work / "samples.json").write_text(json.dumps({
        "indices": indices, "times": times.tolist(), "camera_offsets": dict(zip(cameras, map(float, offsets))),
        "cameras": info}))


def masks(work, gpus, folder="masks", extra=(), module="robohand.recon.instrument_masks"):
    """Run ``module`` for every camera without ``<work>/<folder>/<camera>.npz``, spread over the GPUs."""
    cameras = list(json.loads((work / "samples.json").read_text())["cameras"])
    todo = [c for c in cameras if not (work / folder / f"{c}.npz").exists()]
    if todo and folder == "masks":                   # the first pass asks the VLM: fail early if its server is down
        requests.post(URL, json={}, timeout=10)
    (work / "logs").mkdir(exist_ok=True)
    procs = []
    for i, c in enumerate(todo):
        log = open(work / "logs" / f"{folder}-{c}.log", "w")
        procs.append((c, subprocess.Popen([PY, "-m", module, str(work), c, *map(str, extra),
                                           "--device", f"cuda:{gpus[i % len(gpus)]}"], stdout=log, stderr=subprocess.STDOUT,
                                          env=child_env(OMP_NUM_THREADS="4"))))
    failed = [c for c, p in procs if p.wait() != 0]
    if failed:
        raise RuntimeError(f"{folder} failed for {failed}; see {work / 'logs'}")


def render(session, work, hands_path, video, gpu):
    samples = json.loads((work / "samples.json").read_text())
    from ..sim.webcam_replay import RecordedView
    cams = Session(session).cameras

    def roi(camera):
        # the largest centred crop whose pixels the lens model maps back reliably (corners may fold back)
        for shrink in np.arange(0, .3, .02):
            box = [round(camera.width * shrink), round(camera.height * shrink),
                   round(camera.width * (1 - shrink)), round(camera.height * (1 - shrink))]
            try:
                RecordedView(camera, box)
                return box
            except ValueError:
                continue
        raise ValueError(f"No crop of {camera.name} inverts reliably")
    layout = {"times": samples["times"], "camera_offsets": samples["camera_offsets"],
              "cameras": {c: {"native_roi": roi(cams[c])} for c in samples["cameras"] if c.startswith("rgb4k")}}
    (work / "layout.json").write_text(json.dumps(layout))
    # EGL libraries unpacked under data/runtime on the GPU server, which has none installed
    egl = Path("data/runtime/root/usr/lib/x86_64-linux-gnu").resolve()
    env = child_env(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES=str(gpu),
                    LD_LIBRARY_PATH=f"{egl}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    subprocess.run([PY, "-m", "robohand.sim.replay_mano", str(hands_path), "--tools", str(work / "tracks-smoothed.json"),
                    "--webcam-session", str(session), "--webcam-layout", str(work / "layout.json"), "--webcam-cameras",
                    "rgb4k_1", "rgb4k_2", "rgb4k_3", "rgb4k_4", "--label", f"automatic instruments: {Path(session).name}",
                    "--render", str(video)], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--gpus", nargs="+", default=["0"])
    parser.add_argument("--step", type=int, default=4, help="hand-timeline samples between tracked samples (30 Hz / 4)")
    parser.add_argument("--workers", type=int, default=128, help="processes for the 3D fits")
    parser.add_argument("--render", type=Path)
    parser.add_argument("--tools", nargs="+", help="instruments to track (default: the task's, from the session path)")
    args = parser.parse_args()
    task = next((k for k in TASKS if k in str(args.session.resolve())), "04_incision_suturing")
    tools = args.tools or TASKS[task]
    args.work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    stamp = lambda what: print(f"[{time.time() - started:5.0f} s] {what}", flush=True)
    hands_path = hands(args.session, args.gpus[0]); stamp("hands")
    frames(args.session, args.work, hands_path, args.step); stamp("frames")
    masks(args.work, args.gpus, extra=("--tools", *tools)); stamp(f"masks {list(tools)}")
    masks(args.work, args.gpus, "pad", module="robohand.recon.pad_track")
    if not (args.work / "pad.json").exists():
        sh("robohand.recon.pad_track", args.work, "--fit", args.session, hands_path, "--workers", args.workers)
    stamp("pad")
    from . import instrument_fusion
    if not (args.work / "tracks-a.json").exists():
        instrument_fusion.run(args.session, args.work, hands_path, args.workers, "masks", "tracks-a.json", "masks-fused")
    stamp("fusion A")
    masks(args.work, args.gpus, "masks-repaired", ("--repair", args.session, hands_path)); stamp("repair")
    instrument_fusion.run(args.session, args.work, hands_path, args.workers, "masks-repaired", "tracks.json"); stamp("fusion B")
    sh("robohand.recon.smooth_tools", args.work / "tracks.json", "--sigma-frames", SMOOTH * args.step,
       "--out", args.work / "tracks-smoothed.json"); stamp("smooth")
    if args.render:
        render(args.session, args.work, hands_path, args.render, args.gpus[0]); stamp("render")


if __name__ == "__main__":
    main()
