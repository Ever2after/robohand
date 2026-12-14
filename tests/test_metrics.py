import numpy as np
from scipy.spatial.transform import Rotation

from robohand.recon import metrics


def row(index, x, angle=0.):
    q = Rotation.from_euler("z", angle, degrees=True).as_quat(scalar_first=True)
    return {"index": index, "source": "silhouette", "position_m": [x, 0., 0.], "tip_m": [x + .1, 0., 0.],
            "quaternion_wxyz": q.tolist(), "opening_deg": 0.}


def test_spikes_counts_a_sample_off_both_neighbours_but_not_a_steady_move():
    steady = [row(4 * k, .01 * k) for k in range(5)]
    assert metrics.spikes(steady) == 0
    spiked = [row(0, 0.), row(4, .05), row(8, 0.)]          # 5 cm off the midpoint of its neighbours
    assert metrics.spikes(spiked) == 1
    turned = [row(0, 0.), row(4, 0., 45.), row(8, 0.)]      # 45 deg off
    assert metrics.spikes(turned) == 1
    apart = [row(0, 0.), row(20, .05), row(40, 0.)]         # neighbours too far away to judge
    assert metrics.spikes(apart) == 0


def test_second_differences_in_mm_on_consecutive_frames_only():
    points = {0: np.zeros(3), 1: np.array([.001, 0, 0]), 2: np.array([.004, 0, 0]), 5: np.zeros(3)}
    assert np.allclose(metrics.second_differences(points), [2.])


def test_closest_point_of_crossing_rays():
    rays = [(np.array([0., 0., 1.]), np.array([0., 0., -1.])), (np.array([1., 0., 0.]), np.array([-1., 0., 0.]))]
    point, spread = metrics.closest_point(rays)
    assert np.allclose(point, 0., atol=1e-12) and spread < 1e-12


def test_pose_at_frame_interpolates_within_the_gap_only():
    track = {"anchors": [row(0, 0.), row(4, .04), row(40, .4)]}
    assert np.allclose(metrics.pose_at_frame(track, 1., 8).position, [.01, 0, 0])
    assert np.allclose(metrics.pose_at_frame(track, 4, 8).position, [.04, 0, 0])
    assert metrics.pose_at_frame(track, 20., 8) is None
