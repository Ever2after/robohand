"""Match MuJoCo pixels and timestamps to the recorded webcam views."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import mujoco
import numpy as np

from ..calibration.geometry import board_model
from ..recon.session import Session, iter_frames

CAMERAS = ("rgb4k_2", "rgb4k_3")
PANEL_SIZE = (640, 416)
BACKGROUND = (20, 33, 51)


class RecordedView:
    def __init__(self, camera, roi, panel_size=PANEL_SIZE):
        self.camera = camera
        self.roi = np.asarray(roi, dtype=int)
        self.panel_size = panel_size
        crop_size = self.roi[2:] - self.roi[:2]
        if (self.roi[:2] < 0).any() or (crop_size <= 0).any() or (self.roi[2:] > [camera.width, camera.height]).any():
            raise ValueError(f"Invalid recorded image crop for {camera.name}")
        self.size = tuple(int(x) for x in np.rint(crop_size * min(np.asarray(panel_size) / crop_size)))
        self.scale = np.asarray(self.size) / crop_size
        self.offset = (np.asarray(panel_size) - self.size) // 2

        # The lens map samples a centered pinhole render at the ray of each recorded pixel.
        w, h = self.size
        grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1)
        pixels = (grid + .5) / self.scale + self.roi[:2] - .5
        rays = camera.normalize(pixels)
        bearing = np.concatenate((rays, np.ones(rays.shape[:-1] + (1,))), axis=-1).reshape(-1, 3)
        reprojection = cv2.projectPoints(np.nan_to_num(bearing), np.zeros(3), np.zeros(3), camera.K,
                                         camera.dist)[0].reshape(pixels.shape)
        # A lens polynomial fitted only near the board can fold back towards the image corners; pixels whose
        # ray does not project back onto them are left empty in the render.
        valid = np.isfinite(rays).all(axis=-1) & (np.linalg.norm(reprojection - pixels, axis=-1) <= 1)
        if valid.mean() < .9:
            raise ValueError(f"The lens calibration does not invert reliably across the crop for {camera.name}")
        self.invalid_share = float(1 - valid.mean())
        rays = np.where(valid[..., None], rays, 0.)
        self.focal = float(np.max(np.diag(camera.K)[:2] * self.scale)) * 1.15
        extent = np.abs(rays).max(axis=(0, 1)) * self.focal
        self.render_size = tuple(int(n) for n in 2 * np.ceil(extent + 2))
        self.map = (rays * self.focal + (np.asarray(self.render_size) - 1) / 2).astype(np.float32)
        self.map[~valid] = -1                      # outside the render: cv2.remap fills it with black

    def native_to_panel(self, pixels):
        return (np.asarray(pixels) - self.roi[:2] + .5) * self.scale - .5 + self.offset

    def attach(self, spec):
        rotation = self.camera.R
        # OpenCV sees along +Z with Y down. MuJoCo sees along -Z with Y up.
        axes = np.r_[rotation.T[:, 0], -rotation.T[:, 1]]
        fovy = np.degrees(2 * np.arctan(self.render_size[1] / (2 * self.focal)))
        spec.worldbody.add_camera(name=self.camera.name, pos=self.camera.center, xyaxes=axes,
                                  mode=mujoco.mjtCamLight.mjCAMLIGHT_FIXED, fovy=fovy, ipd=0.)
        visual = spec.visual.global_
        visual.offwidth = max(visual.offwidth, self.render_size[0])
        visual.offheight = max(visual.offheight, self.render_size[1])

    def _panel(self, image):
        width, height = self.panel_size
        panel = np.empty((height, width, 3), dtype=np.uint8)
        panel[:] = BACKGROUND
        x, y = self.offset
        w, h = self.size
        panel[y:y+h, x:x+w] = image
        return panel

    def recorded_panel(self, bgr):
        x0, y0, x1, y1 = self.roi
        resized = cv2.resize(bgr[y0:y1, x0:x1], self.size, interpolation=cv2.INTER_AREA)
        return self._panel(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))

    def rendered_panel(self, rgb):
        warped = cv2.remap(rgb, self.map, None, interpolation=cv2.INTER_LINEAR)
        return self._panel(warped)


def recorded_views(directory, layout, cameras=CAMERAS):
    session = Session(directory)
    views = []
    for name in cameras:
        camera = session.cameras[name]
        camera.offset = float(layout["camera_offsets"][name])
        crop = layout["cameras"][name]
        views.append(RecordedView(camera, crop.get("webcam_roi", crop["native_roi"])))
    return tuple(views), session.calibration["board"]


def attach_board_texture(spec, board):
    sx, sy = board["squares"]
    width, height = (sx * 100, sy * 100)
    gray = board_model(board).generateImage((width, height), marginSize=0)
    data = np.repeat(gray[..., None], 3, axis=2)
    texture = "recorded_charuco"
    spec.add_texture(name=texture, type=mujoco.mjtTexture.mjTEXTURE_2D, width=width, height=height,
                     nchannel=3, data=data.ravel())
    material = spec.material("board")
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
    material.texrepeat = [1, 1]
    material.specular = 0.
    geom = spec.geom("board")
    # Place the printed surface at the calibration plane, slightly above the tabletop.
    x, y = np.asarray(board["size_m"]) / 2
    geom.pos = [x, -y, -.0002]
    geom.size = [x, y, .0002]
    spec.geom("table").pos[2] -= .0004


def get_frames(views, times, directory: Path):
    """Decode each original stream once, retaining only synchronized display pixels."""
    def extract(view):
        camera = view.camera
        nearest = camera.frames_at(times)
        by_source = {}
        for index, frame in enumerate(camera.frames[nearest]):
            by_source.setdefault(int(frame), []).append(index)
        width, height = view.panel_size
        frames = np.memmap(directory / camera.name, mode="w+", dtype=np.uint8,
                           shape=(len(times), height, width, 3))
        count = 0
        for source, image in iter_frames(camera, by_source):
            panel = view.recorded_panel(image)
            for i in by_source[source]:
                frames[i] = panel
                count += 1
        if count != len(times):
            raise OSError(f"Decoded {count} of {len(times)} displayed frames for {camera.name}")
        return frames

    with ThreadPoolExecutor(max_workers=len(views)) as pool:
        return tuple(pool.map(extract, views))
