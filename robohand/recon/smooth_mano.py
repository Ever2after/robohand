"""Smooth neighboring MANO poses and rebuild the board-frame meshes."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .skeleton import palm_frame


def smooth_rotations(rotations, sigma_frames):
    """Filter rotation matrices along time and project the mean back to SO(3)."""
    mean = gaussian_filter1d(rotations, sigma_frames, axis=0, mode="nearest", truncate=3)
    u, _, vh = np.linalg.svd(mean)
    u[..., :, -1] *= np.linalg.det(u @ vh)[..., None]
    return u @ vh


def smooth_parameters(times, rotations, translations, sigma_frames):
    """Filter within each contiguous hand track and project rotations back to SO(3)."""
    if not np.isfinite(sigma_frames) or sigma_frames <= 0:
        raise ValueError("sigma_frames must be positive")
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("times must contain increasing finite timestamps")

    rotations_out = rotations.copy()
    translations_out = translations.copy()
    present = np.isfinite(rotations).all(axis=(2, 3, 4)) & np.isfinite(translations).all(axis=-1)
    gap_limit = 1.5 * np.median(np.diff(times)) if len(times) > 1 else np.inf
    for side in range(rotations.shape[1]):
        frames = np.flatnonzero(present[:, side])
        breaks = (np.diff(frames) != 1) | (np.diff(times[frames]) > gap_limit)
        for run in np.split(frames, np.flatnonzero(breaks) + 1):
            if len(run) < 2:
                continue
            translations_out[run, side] = gaussian_filter1d(
                translations[run, side], sigma_frames, axis=0, mode="nearest", truncate=3,
            )
            rotations_out[run, side] = smooth_rotations(rotations[run, side], sigma_frames)

    return rotations_out, translations_out, present


def smooth_track(track, model, sigma_frames):
    import torch

    joint_rotations = track["mano_pose"]
    board_rotation = track["mano_board_rotation"]
    rotations = np.concatenate((board_rotation[:, :, None], joint_rotations), axis=2)
    rotations, translations, present = smooth_parameters(
        track["times"], rotations, track["mano_translation"], sigma_frames,
    )
    faces = np.stack((model.faces[:, ::-1], model.faces))
    if not np.array_equal(faces, track["mano_faces"]):
        raise ValueError("The MANO asset does not match the source mesh topology")

    joints = track["joints"].copy()
    vertices = track["mano_vertices"].copy()
    with torch.inference_mode():
        for side in range(2):
            indices = np.flatnonzero(present[:, side])
            if not len(indices):
                continue
            shape = model.tensor(track["mano_betas"][side])[None]
            for start in range(0, len(indices), 96):
                rows = indices[start:start + 96]
                pose = model.tensor(rotations[rows, side, 1:])
                wrist = model.tensor(rotations[rows, side, 0]).transpose(-1, -2)
                shift = model.tensor(translations[rows, side])[:, None]
                hand_joints, hand_vertices = model.forward(pose, shape, side)
                joints[rows, side] = (hand_joints @ wrist + shift).cpu().numpy()
                vertices[rows, side] = (hand_vertices @ wrist + shift).cpu().numpy()

    return {
        **track,
        "joints": joints,
        "fitted": joints,
        "palm_rotation": np.stack([palm_frame(joints[:, side], side) for side in range(2)], axis=1),
        "palm_origin": joints[:, :, 0],
        "mano_vertices": vertices,
        "mano_board_rotation": rotations[:, :, 0],
        "mano_pose": rotations[:, :, 1:],
        "mano_translation": translations,
        "mano_smoothing_sigma_frames": np.asarray(sigma_frames),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--mano-model", type=Path, required=True)
    parser.add_argument("--sigma-frames", type=float, default=1.25)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".npz":
        parser.error("--out must be an .npz path")
    if args.out.resolve() == args.trajectory.resolve():
        parser.error("--out must differ from the input trajectory")
    if not np.isfinite(args.sigma_frames) or args.sigma_frames <= 0:
        parser.error("--sigma-frames must be positive")

    from .mano_fit import Fitter

    with np.load(args.trajectory, allow_pickle=False) as data:
        track = dict(data)
    result = smooth_track(track, Fitter(args.mano_model, args.device), args.sigma_frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mano-smoothing-", dir=args.out.parent) as tmp:
        temporary = Path(tmp) / "smoothed.npz"
        np.savez_compressed(temporary, **result)
        temporary.replace(args.out)
    print(f"Smoothed {len(result['times'])} frames (sigma {args.sigma_frames:g} frames) to {args.out}")


if __name__ == "__main__":
    main()
