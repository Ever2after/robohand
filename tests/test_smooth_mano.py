import numpy as np
from scipy.spatial.transform import Rotation

from robohand.recon.smooth_mano import smooth_parameters


def test_smoothing_keeps_proper_rotations_and_separates_motion_runs():
    times = np.array([0, 1, 2, 12, 13, 14]) / 30
    angles = [179, -179, 179, -45, -45, -45]
    wrist = Rotation.from_euler("z", np.array(angles)[:, None], degrees=True).as_matrix()
    rotations = np.repeat(wrist[:, None, None], 2, axis=1)
    translations = np.zeros((6, 2, 3))
    translations[:3, :, 0] = [0, 1]
    translations[1, 0, 0] = 2
    translations[2, 1] = np.nan
    translations[3:, :, 0] = [10, 20]

    smooth, shifted, present = smooth_parameters(times, rotations, translations, 1.25)
    assert 0 < shifted[1, 0, 0] < 2
    np.testing.assert_allclose(shifted[:2, 1, 0], 1)
    np.testing.assert_allclose(shifted[3:, :, 0], translations[3:, :, 0])
    assert not present[2, 1] and np.isnan(shifted[2, 1]).all()
    assert (smooth[:3, 0, 0, 0, 0] < -.99).all()
    matrices = smooth[present].reshape(-1, 3, 3)
    np.testing.assert_allclose(np.linalg.det(matrices), np.ones(len(matrices)), atol=1e-10)
