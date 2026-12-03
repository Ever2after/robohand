from types import SimpleNamespace

import numpy as np

from robohand.recon import compare


def test_paired_comparison_uses_same_reference_timing_and_reports_missing_landmarks(monkeypatch):
    joints = np.zeros((3, 2, 21, 3))
    baseline = {"times": np.arange(3) / 30, "cameras": np.array(["d405", "d435_1"]),
                "offsets": np.zeros(2), "valid": np.ones((3, 2, 21), bool), "joints": joints}
    alternative = {**baseline, "offsets": np.array([0.015, 0.0]), "valid": baseline["valid"].copy()}
    alternative["valid"][0, 0, 4] = False
    def depth_check(session, tracks, *, every, selection):
        assert tracks[0] is baseline
        assert tracks[1] is alternative
        assert selection.sum() == 3 * 2 * 21 - 1
        return [{"distance": np.where(selection, distance, np.nan),
                 "seen": selection, "free": np.zeros_like(selection), "cameras": ["d405"]}
                for distance in (0.003, 0.004)]

    monkeypatch.setattr(compare, "check_many", depth_check)
    report = compare.compare(SimpleNamespace(), {"baseline": baseline, "alternative": alternative}, every=1)
    assert report["methods"]["baseline"]["groups"]["fingertips"]["n"] == 29
    assert report["methods"]["alternative"]["groups"]["fingertips"]["median_mm"] == 4.0
    assert report["methods"]["alternative"]["valid_joint_pct"] < 100


def test_camera_normalize_round_trip_with_distortion():
    from pathlib import Path

    from robohand.recon.session import Camera

    camera = Camera("d405", "realsense", 1280, 720,
                    np.array([[640., 0., 640.], [0., 640., 360.], [0., 0., 1.]]),
                    np.array([-.16, .03, .005, -.005, .0]), np.eye(4),
                    Path("unused.mp4"), np.array([0, 1]), np.array([0., 1 / 30]))
    points = np.array([[.1, .05, .4], [-.3, .2, .7], [.01, -.01, .2]])
    np.testing.assert_allclose(camera.normalize(camera.project(points)),
                               points[:, :2] / points[:, 2:], atol=1e-7)


def test_masked_cloud_keeps_only_hand_pixels_in_crop_coordinates():
    from pathlib import Path

    from robohand.recon.session import Camera
    from robohand.recon.validate import masked_cloud

    camera = Camera("d405", "realsense", 40, 30, np.array([[100., 0., 20.], [0., 100., 15.], [0., 0., 1.]]),
                    np.zeros(5), np.eye(4), Path("unused.mp4"), np.array([0]), np.array([0.]))
    depth = np.full((30, 40), .3, np.float32)
    depth[0, 0] = np.nan
    mask = np.zeros((10, 10), bool)       # crop origin (10, 5), half scale -> native x 10..29, y 5..24
    mask[2:4, 3:5] = True                 # nearest crop pixel -> native x 16..19, y 8..11
    points = masked_cloud(camera, depth, mask, np.array([10., 5.]), np.array([.5, .5]), stride=1)
    assert len(points) == 16
    np.testing.assert_allclose(points[:, 2], .3, rtol=1e-6)
    uv = camera.project(points)
    np.testing.assert_allclose(np.unique(np.round(uv[:, 0])), [16, 17, 18, 19])
    np.testing.assert_allclose(np.unique(np.round(uv[:, 1])), [8, 9, 10, 11])
