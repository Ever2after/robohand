"""The camera frame record shared by tracking, the studio previews and replay."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    number: int
    timestamp: float
    rgb: np.ndarray
    depth: np.ndarray | None
    camera: object | None
    calibrated: bool = False
