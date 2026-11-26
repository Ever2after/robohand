"""Depth display palette shared by live capture and offline replay."""
import numpy as np


def make_lut():
    stops = np.array([[255, 225, 120], [255, 122, 82], [192, 67, 172],
                      [87, 82, 205], [56, 153, 224], [64, 218, 213]])
    return np.stack([np.interp(np.linspace(0, 5, 256), np.arange(6), stops[:, k])
                     for k in range(3)], axis=1).astype(np.uint8)


LUT = make_lut()
