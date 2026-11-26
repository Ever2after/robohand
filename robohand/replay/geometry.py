"""Camera geometry shared by desktop and headless replay."""

import numpy as np


def camera_rays(intrinsics):
    """Vectorized librealsense deprojection, with axial depth=1 meter.

    D405 Brown-Conrady models work offline without the hardware SDK. The ten
    iterations (including inverse-model tangential correction) match
    rs2_deproject_pixel_to_point in librealsense/src/rs.cpp (Apache-2.0).
    Other supported SDK models retain the original implementation when installed.
    """
    model = intrinsics.get("model", "distortion.none").split(".")[-1]
    if model == "modified_brown_conrady":
        raise ValueError("이 보정 모델은 직접 역투영을 지원하지 않습니다.")
    if model in {"none", "inverse_brown_conrady", "brown_conrady"}:
        yy, xx = np.indices((intrinsics["height"], intrinsics["width"]), dtype=np.float32)
        x = (xx - np.float32(intrinsics["ppx"])) / np.float32(intrinsics["fx"])
        y = (yy - np.float32(intrinsics["ppy"])) / np.float32(intrinsics["fy"])
        k = np.asarray(intrinsics.get("coeffs", [0.] * 5), dtype=np.float32)
        if model != "none" and np.any(k):
            xo, yo = x.copy(), y.copy()
            for _ in range(10):
                r2 = x*x + y*y
                inverse = 1 / (1 + ((k[4]*r2 + k[1])*r2 + k[0])*r2)
                xq, yq = (x/inverse, y/inverse) if model == "inverse_brown_conrady" else (x, y)
                dx = 2*k[2]*xq*yq + k[3]*(r2 + 2*xq*xq)
                dy = 2*k[3]*xq*yq + k[2]*(r2 + 2*yq*yq)
                x, y = (xo-dx)*inverse, (yo-dy)*inverse
        return np.stack((x, y, np.ones_like(x)), axis=-1)
    try:
        import pyrealsense2 as rs
    except ImportError as error:
        raise ValueError(f"보정 모델 {model}은 선택 패키지 pyrealsense2가 필요합니다.") from error
    intr = rs.intrinsics()
    for key in ("width", "height", "fx", "fy", "ppx", "ppy"):
        setattr(intr, key, intrinsics[key])
    intr.model = getattr(rs.distortion, model)
    intr.coeffs = intrinsics.get("coeffs", [0.0]*5)
    points = [rs.rs2_deproject_pixel_to_point(intr, [x,y], 1.0)
              for y in range(intr.height) for x in range(intr.width)]
    return np.asarray(points, dtype=np.float32).reshape(intr.height, intr.width, 3)
