"""Fit a shared-shape MANO mesh to WiLoR multi-view hand tracks in board coordinates."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from robohand.recon.hands3d import HANDS, MAX_GAP, observations_path
from robohand.recon.session import Session
from robohand.recon.skeleton import palm_frame
from robohand.recon.wilor import legacy_mano_pickle

MANO_TO_21 = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def nearest_samples(times, source_times):
    after = np.clip(np.searchsorted(source_times, times), 1, len(source_times) - 1)
    before = after - 1
    return np.where(abs(times - source_times[before]) <= abs(source_times[after] - times), before, after)


def pose_priors(session, track):
    """Use the nearest supported view with the greatest number of inlier joints."""
    times = track["times"]
    shape = (len(times), 2)
    best = np.zeros(shape)
    pose = np.full((*shape, 15, 3, 3), np.nan, np.float32)
    betas = np.full((*shape, 10), np.nan, np.float32)
    for view, (camera, offset) in enumerate(zip(track["cameras"], track["offsets"])):
        with np.load(observations_path(session, camera, "wilor"), allow_pickle=False) as data:
            clock = data["times"] - offset
            nearest = nearest_samples(times, clock)
            confidence = data["wilor"][nearest, :, 0, 2]
            inliers = track["inliers"][..., view].sum(-1)
            shape_view = data["betas"][nearest]
            nearby = abs(times - clock[nearest]) <= MAX_GAP / 2
            quality = np.where(nearby[:, None] & np.isfinite(shape_view).all(-1), inliers * confidence, 0)
            keep = quality > best
            best[keep] = quality[keep]
            pose[keep] = data["pose"][nearest][keep]
            betas[keep] = shape_view[keep]
    return pose, betas


def rotation(value):
    """Decode the first two columns of a rotation with Gram-Schmidt."""
    x = F.normalize(value[..., 0], dim=-1)
    y = F.normalize(value[..., 1] - (x * value[..., 1]).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)


def rigid(source, target, weights):
    """Weighted proper rigid transform for each frame, using row vectors."""
    w = weights[..., None] / weights.sum(-1, keepdim=True)[..., None]
    a, b = (source * w).sum(-2, keepdim=True), (target * w).sum(-2, keepdim=True)
    covariance = ((source - a) * w).transpose(-1, -2) @ (target - b)
    u, _, vh = torch.linalg.svd(covariance)
    u[..., -1] *= torch.linalg.det(u @ vh)[..., None]
    align = u @ vh
    return align, (b - a @ align).squeeze(-2)


class Fitter:
    def __init__(self, asset, device):
        from smplx import MANOLayer
        from smplx.vertex_ids import vertex_ids

        self.device = torch.device(device)
        with legacy_mano_pickle():
            self.layer = MANOLayer(model_path=str(asset), flat_hand_mean=True).to(self.device)
        self.tips = list(vertex_ids["mano"].values())
        self.faces = self.layer.faces.astype(np.int32)

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def forward(self, pose, shape, side):
        identity = torch.eye(3, device=self.device).expand(len(pose), 1, 3, 3)
        mesh = self.layer(global_orient=identity, hand_pose=pose, betas=shape.expand(len(pose), -1))
        joints = torch.cat((mesh.joints[:, :16], mesh.vertices[:, self.tips]), dim=1)[:, MANO_TO_21]
        mirror = self.tensor([-1 if side == 0 else 1, 1, 1])
        return joints * mirror, mesh.vertices * mirror

    def fit(self, pose, shape, side, target, weight, iterations):
        prior, shape = self.tensor(pose), self.tensor(shape)[None]
        target, weight = self.tensor(np.nan_to_num(target)), self.tensor(weight)
        initial = prior[..., :2].contiguous()
        with torch.no_grad():
            joints, _ = self.forward(rotation(initial), shape, side)
            align, shift = rigid(joints, target, weight)
        internal = torch.nn.Parameter(initial.clone())
        align = torch.nn.Parameter(align[..., :2].contiguous())
        shift = torch.nn.Parameter(shift)
        optim = torch.optim.Adam([{"params": [internal, align]}, {"params": [shift], "lr": 0.002}], lr=0.015)
        for _ in range(iterations):
            optim.zero_grad(set_to_none=True)
            joints, _ = self.forward(rotation(internal), shape, side)
            predicted = joints @ rotation(align) + shift[:, None]
            error = F.smooth_l1_loss(predicted / .01, target / .01, reduction="none").sum(-1)
            loss = (error * weight).sum() / weight.sum() + .08 * (internal - initial).square().mean()
            loss.backward()
            optim.step()
        with torch.no_grad():
            pose, align = rotation(internal), rotation(align)
            joints, mesh = self.forward(pose, shape, side)
            return tuple(value.cpu().numpy() for value in (
                joints @ align + shift[:, None], mesh @ align + shift[:, None], pose, align.transpose(-1, -2), shift,
            ))


def fit_track(session, track, model, iterations, batch_size):
    poses, betas = pose_priors(session, track)
    size = len(track["times"])
    fitted = np.full((size, 2, 21, 3), np.nan, np.float32)
    verts = np.full((size, 2, 778, 3), np.nan, np.float32)
    local = np.full_like(poses, np.nan)
    wrist = np.full((size, 2, 3, 3), np.nan, np.float32)
    origin = np.full((size, 2, 3), np.nan, np.float32)
    shape = np.full((2, 10), np.nan, np.float32)
    for side in range(2):
        observed = track["used"][:, side] & track["valid"][:, side]
        weight = np.where(observed, np.clip(track["views"][:, side] - 1, 0, 3) / 3, 0)
        frames = np.flatnonzero((observed.sum(-1) >= 6) & np.isfinite(betas[:, side]).all(-1))
        if not len(frames):
            continue
        shape[side] = np.clip(np.median(betas[frames, side], axis=0), -3, 3)
        for start in range(0, len(frames), batch_size):
            indices = frames[start:start + batch_size]
            result = model.fit(poses[indices, side], shape[side], side,
                               track["joints"][indices, side], weight[indices], iterations)
            fitted[indices, side], verts[indices, side], local[indices, side], wrist[indices, side], origin[indices, side] = result
        print(f"{HANDS[side]}: fitted MANO in {len(frames)}/{size} frames", flush=True)
    if not np.isfinite(verts).any():
        raise ValueError("No frames have enough multi-view WiLoR observations for MANO")
    palms = np.stack([palm_frame(fitted[:, side], side) for side in range(2)], axis=1)
    return {
        **track, "joints": fitted, "fitted": fitted,
        "valid": track["valid"] & np.isfinite(fitted).all(-1),
        "palm_rotation": palms, "palm_origin": fitted[:, :, 0],
        "triangulated_joints": track["joints"],
        "mano_vertices": verts, "mano_faces": np.stack((model.faces[:, ::-1], model.faces)),
        "mano_pose": local, "mano_board_rotation": wrist, "mano_translation": origin, "mano_betas": shape,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--mano-model", type=Path, required=True)
    parser.add_argument("--result", default="hands3d_wilor.npz")
    parser.add_argument("--out", default="hands3d_wilor_mano.npz")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=96)
    args = parser.parse_args()
    if min(args.iterations, args.batch_size) < 1:
        parser.error("iterations and batch size must be positive")
    session = Session(args.session)
    with np.load(session.recon / args.result, allow_pickle=False) as file:
        track = dict(file)
    if not np.all(track["sources"] == "wilor"):
        parser.error("--result must come from hands3d --source wilor")
    fitted = fit_track(session, track, Fitter(args.mano_model, args.device), args.iterations, args.batch_size)
    output = session.recon / args.out
    np.savez_compressed(output, **fitted)
    print(output)


if __name__ == "__main__":
    main()
