"""Generate calibrated multi-view observations with the official WiLoR model."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import inspect
from pathlib import Path
import sys
import types

import cv2
import numpy as np

from robohand.recon.hands3d import observations_path
from robohand.recon.session import Session, iter_frames


@contextmanager
def legacy_mano_pickle():
    """Load official MANO files containing pre-NumPy-2 Chumpy objects."""
    aliases = dict(int=int, float=float, complex=complex, object=object, unicode=str, str=str)
    missing = [name for name in aliases if name not in vars(np)]
    needs_argspec = not hasattr(inspect, "getargspec")
    for name in missing:
        setattr(np, name, aliases[name])
    if needs_argspec:
        inspect.getargspec = inspect.getfullargspec
    try:
        yield
    finally:
        for name in missing:
            delattr(np, name)
        if needs_argspec:
            delattr(inspect, "getargspec")


RENDERERS = {"wilor.utils.renderer": "Renderer", "wilor.utils.mesh_renderer": "MeshRenderer"}


def skip_renderers():
    """``wilor.utils`` imports its pyrender renderers when the package loads, and pyrender needs an OpenGL
    platform (EGL, OSMesa or GLX). This module never renders (``init_renderer=False``), so stand-in modules
    take the renderers' place and pyrender is never imported."""
    for name, attribute in RENDERERS.items():
        if name in sys.modules:
            continue

        def unavailable(*args, _attribute=attribute, **kwargs):
            raise RuntimeError(f"{_attribute} is not loaded: robohand.recon.wilor runs WiLoR without rendering")

        module = types.ModuleType(name)
        setattr(module, attribute, type(attribute, (), {"__init__": unavailable}))
        sys.modules[name] = module


class WiLoR:
    def __init__(self, source, assets, device, batch_size, *, detect=True):
        import torch

        sys.path.insert(0, str(source.resolve()))
        skip_renderers()
        from wilor.configs import get_config
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        from wilor.models import WiLoR as Model

        pretrained = assets.resolve() / "pretrained_models"
        cfg = get_config(str(pretrained / "model_config.yaml"))
        cfg.defrost()
        cfg.MODEL.BBOX_SHAPE = [192, 256]
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
        cfg.MANO.MODEL_PATH = str(assets.resolve() / "mano_data" / "mano" / "MANO_RIGHT.pkl")
        cfg.MANO.MEAN_PARAMS = str(assets.resolve() / "mano_data" / "mano_mean_params.npz")
        cfg.freeze()
        with legacy_mano_pickle():
            self.model = Model.load_from_checkpoint(
                str(pretrained / "wilor_final.ckpt"), map_location="cpu",
                cfg=cfg, init_renderer=False, strict=False, weights_only=False,
            ).to(device).eval()
        if detect:
            from ultralytics import YOLO
            self.detector = YOLO(pretrained / "detector.pt")
        self.dataset = ViTDetDataset
        self.cfg = cfg
        self.torch = torch
        self.device = torch.device(device)
        self.batch_size = batch_size

    def forward(self, patches):
        torch = self.torch
        inputs = torch.as_tensor(np.stack(patches), device=self.device)
        with torch.inference_mode(), torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda",
        ):
            return self.model({"img": inputs})

    def mesh_from_box(self, bgr, box, side, *, refine=None):
        """Run the regressor on one externally tracked hand and project its mesh to image pixels."""
        item = self.dataset(self.cfg, bgr, np.asarray(box)[None], np.array([side]), rescale_factor=2.0)[0]
        output = self.forward([item["img"]])
        faces = np.asarray(self.model.mano.faces, dtype=np.uint16)
        if not side:
            faces = faces[:, ::-1].copy()
        if refine is not None:
            prior = output["pred_mano_params"]
            fitted = refine(prior["hand_pose"].float().cpu().numpy().reshape(1, 15, 3, 3),
                            prior["betas"][0].float().cpu().numpy(), side)
            if fitted is not None:
                return *fitted, faces
        vertices = output["pred_vertices"][0].float().cpu().numpy()
        translation = output["pred_cam_t"][0].float().cpu().numpy()
        focal = output["focal_length"][0].float().cpu().numpy() / self.cfg.MODEL.IMAGE_SIZE
        xyz = vertices + translation
        if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0):
            raise ValueError("Invalid MANO projection")
        uv = xyz[:, :2] / xyz[:, 2:] * focal
        uv[:, 0] *= 2 * side - 1
        uv = uv * item["box_size"] + item["box_center"]
        vertices[:, 0] *= 2 * side - 1
        return vertices, uv.astype(np.float32), faces

    def crops(self, images, roi):
        x0, y0, x1, y1 = roi
        regions = [image[y0:y1, x0:x1] for image in images]
        results = self.detector.predict(regions, conf=0.25, iou=0.5, imgsz=640,
                                        device=str(self.device), verbose=False)
        for row, (image, result) in enumerate(zip(images, results)):
            boxes = result.boxes.data.cpu().numpy()
            for side in range(2):
                candidates = boxes[boxes[:, 5] == side]
                if not len(candidates):
                    continue
                x, y, right, bottom, score, _ = candidates[candidates[:, 4].argmax()]
                box = np.array([x+x0, y+y0, right+x0, bottom+y0])
                center = (box[:2] + box[2:]) / 2
                radius = max(16, 2.5 * (box[2:] - box[:2]).max())
                lo = np.maximum(np.floor(center - radius).astype(int), 0)
                hi = np.minimum(np.ceil(center + radius).astype(int), image.shape[1::-1])
                patch = image[lo[1]:hi[1], lo[0]:hi[0]]
                dataset = self.dataset(self.cfg, patch, (box - np.tile(lo, 2))[None],
                                       np.array([side]), rescale_factor=2.0)
                item = dataset[0]
                yield row, side, score, item["img"], item["box_center"] + lo, item["box_size"]

    def predict(self, images, roi, *, include_mesh=False):
        crops = list(self.crops(images, roi))
        for start in range(0, len(crops), self.batch_size):
            batch = crops[start:start+self.batch_size]
            rows, sides, scores, patches, centers, sizes = zip(*batch)
            output = self.forward(patches)
            kp = output["pred_keypoints_2d"].float().cpu().numpy()[:, :21, :2]
            kp[..., 0] *= 2 * np.asarray(sides)[:, None] - 1
            kp = kp * np.asarray(sizes)[:, None, None] + np.asarray(centers)[:, None]
            params = output["pred_mano_params"]
            pose = params["hand_pose"].float().cpu().numpy().reshape(-1, 15, 3, 3)
            betas = params["betas"].float().cpu().numpy().reshape(-1, 10)
            vertices = output["pred_vertices"].float().cpu().numpy() if include_mesh else [None] * len(batch)
            for row, side, score, uv, rotations, shape, mesh in zip(rows, sides, scores, kp, pose, betas, vertices):
                if np.isfinite(uv).all() and np.isfinite(rotations).all() and np.isfinite(shape).all():
                    result = row, side, score, uv, rotations, shape
                    if include_mesh:
                        mesh[:, 0] *= 2 * side - 1
                        yield (*result, mesh)
                    else:
                        yield result


def run_camera(session, camera, model, time_range, force, frame_batch):
    frames, times = camera.samples(time_range)
    output = observations_path(session, camera.name, "wilor")
    output.parent.mkdir(exist_ok=True)
    if output.exists() and not force:
        with np.load(output) as saved:
            if not np.array_equal(saved["frames"], frames):
                raise ValueError(f"{camera.name}: cached frame range differs; use --force")
        return
    region = camera.project(session.workspace_box())
    lo = np.maximum(np.floor(region.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(region.max(0)).astype(int), [camera.width, camera.height])
    if np.any(hi <= lo):
        raise ValueError(f"{camera.name}: projected workspace is outside the image")
    roi = (*lo, *hi)
    observations = np.zeros((len(frames), 2, 21, 3), np.float32)
    rotations = np.full((len(frames), 2, 15, 3, 3), np.nan, np.float32)
    betas = np.full((len(frames), 2, 10), np.nan, np.float32)
    indices = {int(frame): i for i, frame in enumerate(frames)}

    def process(images, rows):
        for offset, side, score, uv, pose, shape in model.predict(images, roi):
            row = rows[offset]
            observations[row, side, :, :2] = uv
            observations[row, side, :, 2] = score
            rotations[row, side] = pose
            betas[row, side] = shape

    images, rows = [], []
    for index, image in iter_frames(camera, frames):
        images.append(image)
        rows.append(indices[index])
        if len(images) == frame_batch:
            process(images, rows)
            images.clear()
            rows.clear()
    if images:
        process(images, rows)

    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, frames=frames, times=times, wilor=observations, pose=rotations, betas=betas)
    temporary.replace(output)
    print(f"{camera.name}: {np.isfinite(betas[..., 0]).sum()} hands in {len(frames)} frames -> {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--source", type=Path, required=True, help="official WiLoR checkout")
    parser.add_argument("--assets", type=Path, required=True, help="official checkpoint, detector and MANO data")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--time-range", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument("--cameras", nargs="+")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--frame-batch", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.frame_batch) < 1:
        parser.error("batch sizes must be positive")
    cv2.setNumThreads(1)
    session = Session(args.session)
    names = args.cameras or session.cameras
    unknown = set(names).difference(session.cameras)
    if unknown:
        parser.error(f"unknown or excluded cameras: {', '.join(sorted(unknown))}")
    model = WiLoR(args.source, args.assets, args.device, args.batch_size)
    for name in names:
        run_camera(session, session.cameras[name], model, args.time_range, args.force, args.frame_batch)


if __name__ == "__main__":
    main()
