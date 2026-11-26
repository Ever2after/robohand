"""Verify downloaded recordings without cameras, Qt, a display or a GPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np

from ..paths import DATA_ROOT, RECORDINGS
from ..replay.web import Replay, recording_folders


def decode_all(path, expected):
    result = subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror", "-threads", "1",
        "-i", str(path), "-map", "0:v:0", "-an", "-fps_mode", "passthrough",
        "-progress", "pipe:1", "-nostats", "-f", "null", "-",
    ], capture_output=True, text=True, check=True)
    frames = [int(line.split("=", 1)[1]) for line in result.stdout.splitlines() if line.startswith("frame=")]
    if not frames or frames[-1] != expected:
        raise ValueError(f"{path}: decoded {frames[-1] if frames else 0}, expected {expected}")
    return frames[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=RECORDINGS)
    parser.add_argument("--full-decode", action="store_true", help="also decode every RGB/raw-depth frame with FFmpeg")
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "replay_verification.json")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    folders = recording_folders(args.recordings)
    if not folders:
        parser.error("No complete recordings found")
    report = {"sessions": [], "full_decode": args.full_decode}
    for name, folder in folders.items():
        replay = Replay(folder)
        try:
            seq = replay.sequence
            result = {"id": name, "count": seq.count, "fps": seq.fps,
                      "calibration": str(seq.calibration_path), "cameras": {}}
            if len(seq.calibrated) != len(seq.camera_keys):
                raise ValueError(f"{name}: missing extrinsics")
            indices = sorted({0, seq.count//4, seq.count//2, seq.count*3//4, seq.count-1})
            decode_jobs = []
            for key, item in seq.sequences.items():
                if item.approximate:
                    raise ValueError(f"{name}/{key}: original uint16 depth missing")
                samples = []
                for index in indices:
                    start = time.monotonic()
                    frame = item.load(index, stride=4, near=item.assumed_range[0], far=item.assumed_range[1])
                    if not np.isfinite(frame.points).all():
                        raise ValueError(f"{name}/{key}/{index}: nonfinite points")
                    samples.append({"index": index, "points": len(frame.points),
                                    "load_ms": round((time.monotonic()-start)*1000, 2)})
                track = {"samples": samples, "raw_uint16": True}
                if not any(sample["points"] for sample in samples):
                    raise ValueError(f"{name}/{key}: all sampled point clouds are empty")
                if args.full_decode:
                    decode_jobs.append((track, "depth_frames_decoded", item.depth_path, item.count))
                    color_track = seq.manifest["tracks"][f"{key}_color"]
                    decode_jobs.append((track, "color_frames_decoded", item.color_path, color_track["frames"]))
                result["cameras"][key] = track
            with ThreadPoolExecutor(max_workers=3) as pool:
                jobs = [(track, field, pool.submit(decode_all, path, count))
                        for track, field, path, count in decode_jobs]
                for track, field, job in jobs:
                    track[field] = job.result()
            if replay.gloves:
                hands = replay.hands_at(seq.count/seq.fps/2)
                if len(hands) != 2:
                    raise ValueError(f"{name}: expected two synchronized hands")
                result["hands"] = [{"side": h["side"], "gap_ms": h["gap_ms"],
                                    "nodes": len(h["points"])} for h in hands]
            report["sessions"].append(result)
            print(f"OK {name}: {seq.count} frames, {len(seq.camera_keys)} cameras, {seq.calibration_path}", flush=True)
        finally:
            replay.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
