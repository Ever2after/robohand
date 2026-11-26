"""Read synchronized original RGB-D, preserving factory intrinsics and extrinsics."""
from pathlib import Path

import numpy as np

from ..replay.reconstruction import MultiSequence, camera_rays
from .geometry import Camera


class RGBDSession:
    def __init__(self, folder):
        self.sequence = MultiSequence(folder)
        self.folder = Path(folder).resolve()
        self.cameras = {}
        for key, sequence in self.sequence.sequences.items():
            if sequence.approximate:
                self.close()
                raise ValueError(f'{key}: lossless uint16 depth is required for fitting')
            extrinsic = self.sequence.transforms[key]
            if extrinsic is None:
                self.close()
                raise ValueError(f'{key}: no serial-matched camera extrinsics')
            self.cameras[key] = Camera(key, sequence.intrinsics, extrinsic.astype(float), camera_rays(sequence.intrinsics))

    def read(self, index):
        views = {}
        for key, item in self.sequence.sequences.items():
            with item.lock:
                raw = item._read('raw', item.depth_path, index, raw=True)
                rgb = item._read('color', item.color_path, index)
            depth = raw.astype(np.float32)*item.scale
            depth[(raw == 0) | (raw == 65535)] = 0
            views[key] = {'rgb': rgb, 'depth': depth, 'camera': self.cameras[key]}
        return views

    def close(self):
        self.sequence.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
