import numpy as np
import pytest

pytest.importorskip("mujoco")

from robohand.sim.replay_mano import Replay, Trajectory


def test_replay_preserves_board_vertices_and_hides_missing_hands():
    base = np.array([[0, 0, 0], [.05, 0, 0], [0, .03, 0], [0, 0, .02]])
    triangles = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    initial = np.stack((base + [.05, .01, .02], base + [.17, .05, .02]))
    changed = initial + [.03, -.12, .06]
    changed[1, 1, 2] += .02
    vertices = np.stack((initial, changed, initial))
    vertices[1, 0] = np.nan
    track = Trajectory(np.array([5, 5 + 1/30, 5 + 2/30]), vertices, np.stack([triangles] * 2))
    np.testing.assert_array_equal(track.frame_indices(30), [0, 1, 2])

    replay = Replay(track)
    for index, sides in enumerate(((0, 1), (1,), (0, 1))):
        assert len(replay.seek(index)) == len(sides)
        assert replay.data.time == track.times[index]
        for hand in replay.hands:
            visible = hand.side in sides
            assert replay.model.geom_rgba[hand.geom, 3] == float(visible)
            assert replay.model.geom_contype[hand.geom] == 0
            if visible:
                rotation = replay.data.geom_xmat[hand.geom].reshape(3, 3)
                board = replay.model.mesh_vert[hand.vertex_slice] @ rotation.T + replay.data.geom_xpos[hand.geom]
                np.testing.assert_allclose(board, track.vertices[index, hand.side], atol=1e-7)


def test_recorded_camera_preserves_pose_and_recovers_distorted_pixel(tmp_path):
    import cv2
    from robohand.recon.session import Camera
    from robohand.sim.scene import workspace
    from robohand.sim.webcam_replay import RecordedView
    import mujoco

    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(np.array([.16, -.27, .31]))[0]
    transform[:3, 3] = [.04, -.2, 1.2]
    intrinsics = np.array([[315., 0., 92.], [0., 290., 106.], [0., 0., 1.]])
    camera = Camera("webcam", "webcam", 320, 240, intrinsics, np.array([-.08, .01, .002, -.002, 0.]),
                    transform, tmp_path / "rgb.mkv", np.arange(2), np.arange(2) / 30)
    view = RecordedView(camera, [30, 12, 280, 200], panel_size=(172, 126))
    spec = workspace()
    view.attach(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    index = model.camera(camera.name).id
    np.testing.assert_allclose(data.cam_xpos[index], camera.center, atol=1e-8)
    np.testing.assert_allclose(data.cam_xmat[index].reshape(3, 3), camera.R.T @ np.diag([1., -1., -1.]), atol=1e-7)

    x, y = 70, 48
    ray = (view.map[y, x] - (np.array(view.render_size) - 1) / 2) / view.focal
    coords, _ = cv2.projectPoints(np.r_[ray, 1.].reshape(1, 3), np.zeros(3), np.zeros(3), camera.K, camera.dist)
    np.testing.assert_allclose(view.native_to_panel(coords.reshape(2)), np.array([x, y]) + view.offset, atol=1e-4)
