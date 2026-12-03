"""ChArUco board geometry and image detection without a camera SDK."""

import cv2
import numpy as np


BOARD_SPEC = {"squares": [7, 5], "square_m": .025, "marker_m": .018,
              "dictionary": "DICT_6X6_250", "size_m": [.175, .125]}


def board_model(spec=None):
    spec = spec or BOARD_SPEC
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    return cv2.aruco.CharucoBoard(tuple(spec["squares"]), spec["square_m"], spec["marker_m"], dictionary)


def world_corners(spec=None):
    points = board_model(spec).getChessboardCorners().astype(np.float64)
    points[:, 1] *= -1
    return points


def camera_matrix(intrinsics):
    return np.array([[intrinsics["fx"], 0, intrinsics["ppx"]],
                     [0, intrinsics["fy"], intrinsics["ppy"]], [0, 0, 1]], dtype=float)


def detect_corners(image, spec=None):
    """Scale only for marker detection, then refine in original pixel coordinates."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.aruco.CharucoDetector(board_model(spec))
    best = {}
    width = gray.shape[1]
    scales = (1,) if width >= 2500 else (1, 2) if width >= 1500 else (1, 2, 3)   # 4K: upscaling only costs time
    for scale in scales:
        enlarged = gray if scale == 1 else cv2.resize(gray, None, fx=scale, fy=scale)
        corners, ids, _, _ = detector.detectBoard(enlarged)
        if ids is None or len(ids) <= len(best):
            continue
        points = np.ascontiguousarray(corners.reshape(-1, 2) / scale, dtype=np.float32)
        cv2.cornerSubPix(gray, points, (2, 2), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .001))
        best = {int(index): point.tolist() for index, point in zip(ids.ravel(), points)}
    return best
