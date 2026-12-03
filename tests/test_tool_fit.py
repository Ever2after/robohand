from pathlib import Path

import numpy as np
import pytest

from robohand.recon.session import Camera


def anchor(index, tip, offset, source="silhouette", opening=3.):
    x, y, z = tip
    return {"index": index, "source": source, "tip_m": list(tip), "position_m": [x - offset, y, z],
            "axis": [1., 0., 0.], "quaternion_wxyz": [1., 0., 0., 0.], "opening_deg": opening}


def test_tool_replay_keeps_unobserved_release_hidden():
    mujoco = pytest.importorskip("mujoco")
    from robohand.sim.tool_replay import ToolAnimator, tool_workspace

    length = .18
    anchors = []
    for index, x, source in ((0, .1, "multiview_axis"), (2, .2, "multiview_axis"), (6, .3, "static_park")):
        anchors.append(anchor(index, (x, -.1, .02), length, source, opening=2.))
    track = {"pad": {"center_m": [.1, -.1], "size_m": [.16, .09], "top_m": .01, "yaw_rad": -.8},
             "tools": {"forceps": {"anchors": anchors, "length_m": length, "max_gap_frames": 6}}}
    model = tool_workspace(track).compile()
    data = mujoco.MjData(model)
    animator = ToolAnimator(model, track, 9)
    joint = int(model.joint("forceps_forceps").qposadr[0])
    assert animator.apply(data, 0) == {"forceps": "fitted"}
    assert animator.apply(data, 1) == {"forceps": "interpolated"}
    np.testing.assert_allclose(data.qpos[joint:joint + 3], [.15 - length, -.1, .02])
    assert animator.apply(data, 4) == {"forceps": "hidden"}
    assert animator.apply(data, 8) == {"forceps": "parked"}
    np.testing.assert_allclose(data.qpos[joint:joint + 3], anchors[-1]["position_m"])


def test_mask_fit_excludes_observed_occlusion():
    pytest.importorskip("mujoco")
    from robohand.recon.tool_silhouettes import MaskView

    camera = Camera("view", "webcam", 120, 100, np.diag([1000., 1000., 1.]), np.zeros(5),
                    np.eye(4), Path("video"), np.array([0]), np.array([0.]))
    observed = np.zeros((100, 120), bool)
    observed[49:54, 30:57] = True
    hand = np.zeros_like(observed)
    hand[22:87, 54:103] = True
    whole = observed.copy()
    whole[49:54, 57:96] = True
    view = MaskView(camera, {"origin": [0, 0], "scale": [1., 1.]}, observed, hand)
    assert view.measure(whole[view.region])[0] < .5
    assert view.measure(whole[view.region] & ~view.occluded)[0] > .96


def test_ring_hole_is_distinct_from_silhouette_center():
    pytest.importorskip("mujoco")
    from robohand.recon.tool_silhouettes import ring_center

    mask = np.zeros((90, 130), bool)
    y, x = np.indices(mask.shape)
    r = np.hypot(x - 25, y - 38)
    mask[(12 <= r) & (r <= 15)] = True
    mask[37:42, 39:111] = True
    np.testing.assert_allclose(ring_center(mask), [25., 38.], atol=.1)


def test_extract_uses_the_recorded_source_frame_mapping(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from robohand.recon import tool_motion_frames

    image = np.zeros((4, 5, 3), np.uint8)

    def frames(camera, wanted):
        assert list(wanted) == [72, 74]
        yield 72, image
        yield 74, image

    monkeypatch.setattr(tool_motion_frames, "iter_frames", frames)
    view = {"frames": {"0": 72, "1": 72, "7": 74}, "native_roi": [0, 0, 5, 4], "image_size": [5, 4]}
    tool_motion_frames.extract(SimpleNamespace(name="cam"), view, [0, 1, 7], tmp_path)
    assert sorted(p.name for p in (tmp_path / "cam").iterdir()) == ["0000.jpg", "0001.jpg", "0007.jpg"]


def test_dense_init_follows_current_grip_through_missing_frames():
    pytest.importorskip("mujoco")
    from robohand.recon.fit_tool_motion import hand_seed

    first = anchor(0, (.1, 0., .03), .03)
    last = anchor(2, (.3, 0., .03), .03)
    centers = np.array([[0, 0, 0], [.16, 0, 0], [.2, 0, 0]])
    rotations = np.repeat(np.eye(3)[None], len(centers), axis=0)
    anchors = [first, last]
    np.testing.assert_allclose(hand_seed(anchors, 1, centers, rotations).position, [.23, 0., .03])
    assert hand_seed(anchors, 0, centers, rotations) is None


def test_tool_smoothing_is_symmetric_and_respects_hidden_gaps():
    pytest.importorskip("mujoco")
    from robohand.recon.smooth_tools import smooth_instrument
    from robohand.sim.tool_replay import sample_pose

    anchors = []
    for frame, z in [(0, 0.), (1, .03), (2, 0.), (6, .01)]:
        source = "static_park" if frame == 6 else "silhouette"
        anchors.append(anchor(frame, (.1, 0., z), .033, source))
    result = smooth_instrument({"anchors": anchors, "max_gap_frames": 4}, 10, 1.25)
    rows = result["anchors"]
    assert 0 < rows[1]["tip_m"][2] < .03
    assert rows[0]["tip_m"][2] == pytest.approx(rows[2]["tip_m"][2])
    assert rows[-1] == anchors[-1]
    for frame in range(3, 6):
        assert sample_pose(rows, [row["index"] for row in rows], frame, result["max_gap_frames"]) == (None, "hidden")


def test_temporal_prediction_is_time_weighted_and_needs_both_sides():
    pytest.importorskip("mujoco")
    from scipy.spatial.transform import Rotation
    from robohand.recon.instrument_common import neighbour_prediction
    from robohand.recon.tool_silhouettes import Pose

    poses = {2: Pose(np.zeros(3), Rotation.identity(), 0.), 8: Pose(np.array([.06, 0, 0]),
                                                                    Rotation.from_euler("z", 60, degrees=True), 12.)}
    times = np.array([0, .2, .4, .5, .6, .7, .8, .9, 1.])   # frame 5 is halfway in time
    middle = neighbour_prediction(poses, times, 5)
    np.testing.assert_allclose(middle.position, [.03, 0, 0])
    assert middle.rotation.magnitude() == pytest.approx(np.radians(30))
    assert middle.opening == pytest.approx(6.)
    assert neighbour_prediction(poses, times, 1) is None


def test_temporal_penalty_is_zero_at_the_prior_and_robust_far_away():
    pytest.importorskip("mujoco")
    from scipy.spatial.transform import Rotation
    from robohand.recon.tool_silhouettes import Pose, temporal_penalty

    prior = Pose(np.zeros(3), Rotation.identity(), 5.)
    assert temporal_penalty(prior, prior, .1, .05) == 0
    near = Pose(np.array([.005, 0, 0]), Rotation.from_euler("x", 10, degrees=True), 5.)
    assert temporal_penalty(near, prior, .1, .05) == pytest.approx(.1 * .5 + .05 * .5)
    flip = Pose(np.zeros(3), Rotation.from_euler("x", 180, degrees=True), 5.)
    assert temporal_penalty(flip, prior, .1, 0.) == pytest.approx(.1 * 17.5)


def test_hand_volume_test_closes_the_wrist_opening():
    from robohand.recon.compare_tools import cap_mesh, penetration_depth, winding

    # A cube with its top face missing, like MANO's open wrist.
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * .04
    faces = np.array([[0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 1, 3], [0, 3, 2]])
    vertices, closed = cap_mesh(corners, faces)
    assert len(closed) == len(faces) + 4
    points = np.array([[.02, .02, .02], [.02, .02, .039], [.06, .02, .02], [.02, .02, .05]])
    np.testing.assert_allclose(np.abs(winding(points, vertices, closed)), [1, 1, 0, 0], atol=1e-6)
    depth = penetration_depth(points, vertices, closed)
    assert depth[0] > 0 and depth[1] > 0 and depth[2] == 0 and depth[3] == 0


def test_paired_interval_flags_a_consistent_shift():
    from robohand.recon.compare_tools import paired

    reference = {i: float(i % 5) for i in range(60)}
    shifted = {i: v - 1. + .01 * (i % 3) for i, v in reference.items()}
    noisy = {i: v + (.5 if i % 2 else -.5) for i, v in reference.items()}
    assert paired(reference, shifted)["significant"] and paired(reference, shifted)["mean_diff"] < -.9
    assert not paired(reference, noisy)["significant"]


def test_marked_end_seen_once_is_placed_on_another_views_axis_plane():
    pytest.importorskip("mujoco")
    from robohand.recon.track_instruments import least_squares_point

    target = np.array([.1, -.2, .05])
    center = np.array([0., 0., .5])
    ray = (center, (target - center) / np.linalg.norm(target - center))
    # A plane through a second camera centre that contains the target.
    other = np.array([.4, .1, .4])
    normal = np.cross(target - other, [0., 0., 1.])
    plane = (other, normal / np.linalg.norm(normal))
    np.testing.assert_allclose(least_squares_point([ray], [plane]), target, atol=1e-9)


def test_instrument_geometry_shares_the_opening_between_hinges():
    pytest.importorskip("mujoco")
    from scipy.spatial.transform import Rotation
    from robohand.recon.tool_silhouettes import Pose, instrument_geometry

    forceps = instrument_geometry("forceps")
    forceps.world_vertices(Pose(np.zeros(3), Rotation.identity(), 8.))
    np.testing.assert_allclose(np.degrees(forceps.data.qpos[7:]), [4., 4.])
    scalpel = instrument_geometry("scalpel_handle", .14)
    assert scalpel.model.nq == 7 and not scalpel.ring_sites
    assert np.ptp(scalpel.world_vertices(Pose(np.zeros(3), Rotation.identity(), 0.))[:, 0]) == pytest.approx(.14, abs=.003)


def test_spike_removal_drops_the_outlier_but_not_the_neighbours_it_pulls():
    from scipy.spatial.transform import Rotation

    from robohand.recon.tool_silhouettes import Pose
    from robohand.recon.instrument_common import drop_spikes

    times = np.arange(10) / 15
    poses = {i: Pose(np.array([.01 * i, 0., 0.]), Rotation.identity(), 0.) for i in range(10)}
    poses[5] = Pose(np.array([.05, .3, .2]), Rotation.from_euler("x", 120, degrees=True), 0.)
    poses[8] = Pose(poses[8].position, Rotation.from_euler("x", 180, degrees=True), 0.)   # a roll flip stays
    assert drop_spikes(poses, times, .18) == [5]
    assert sorted(poses) == [0, 1, 2, 3, 4, 6, 7, 8, 9]


def test_resting_needs_a_second_of_accepted_poses_in_one_place():
    from scipy.spatial.transform import Rotation

    from robohand.recon.tool_silhouettes import Pose
    from robohand.recon.track_instruments import resting, same_place

    still = Pose(np.zeros(3), Rotation.identity(), 0.)
    nudged = Pose(np.array([.003, 0., 0.]), Rotation.from_euler("z", 2, degrees=True), 0.)
    moved = Pose(np.array([.008, 0., 0.]), Rotation.identity(), 0.)
    assert same_place(still, nudged) and not same_place(still, moved)
    assert resting([(0, still), (30, still)]) is None
    assert resting([(0, moved), (10, still), (24, nudged), (40, still)]) is still
    assert resting([(0, still), (10, moved), (20, still), (40, still)]) is None
    # A hand holding the instrument still for a fraction of a second is not a resting place, backwards too.
    assert resting([(496, still), (486, still), (484, nudged), (482, still), (480, still)]) is None
    assert resting([(510, moved), (496, still), (486, still), (466, still)]) is still


def test_a_gap_that_ends_where_it_started_holds_the_instrument_in_place():
    from scipy.spatial.transform import Rotation

    from robohand.recon.tool_silhouettes import Pose
    from robohand.recon.track_instruments import finalize

    class TouchingHands:
        def holder(self, model, pose, index):
            return 0

    still = Pose(np.zeros(3), Rotation.identity(), 0.)
    rows = finalize({10: still, 40: still}, TouchingHands(), None, .1, 8, 2, 60)
    assert [(r["index"], r["source"]) for r in rows] == [(10, "silhouette"), (11, "static_park"), (40, "silhouette")]


def test_batch_crop_is_a_native_square_with_a_metric_margin_inside_the_roi():
    from robohand.recon.track_instruments import SAM_SIDE, batch_crop

    camera = Camera("view", "webcam", 4000, 2000, np.array([[1000., 0, 2000], [0, 1000., 1000], [0, 0, 1]]),
                    np.zeros(5), np.eye(4), Path("video"), np.array([0]), np.array([0.]))
    tool = np.array([[-.1, -.02, 1.], [.1, .02, 1.]])
    crop = batch_crop(camera, [0, 0, 4000, 2000], tool)
    assert crop["origin"] == [1860, 860] and crop["native_size"] == [280, 280] and crop["scale"] == [1., 1.]
    assert crop["px_per_cm"] == pytest.approx(10.) and crop["padding_px"] == 65

    wide = batch_crop(camera, [0, 0, 4000, 2000], np.array([[-1., 0, 1.], [1., 0, 1.]]))
    assert wide["native_size"] == [2080, 2000] and wide["origin"][1] == 0
    assert max(wide["image_size"]) == SAM_SIDE and wide["px_per_cm"] == pytest.approx(10. * SAM_SIDE / 2080, rel=1e-3)

    corner = batch_crop(camera, [100, 50, 4000, 2000], np.array([[-1.95, -.95, 1.], [-1.9, -.9, 1.]]))
    assert corner["origin"] == [100, 50]

    whole = batch_crop(camera, [100, 50, 4000, 2000], tool, whole=True)
    assert whole["origin"] == [100, 50] and whole["native_size"] == [3900, 1950]
    behind = batch_crop(camera, [100, 50, 4000, 2000], np.array([[.1, 0, -1.], [0, 0, 1e-4]]))
    assert behind["native_size"] == [3900, 1950]


def test_crop_frames_cuts_the_batch_crop_out_of_the_stored_roi_frames(tmp_path):
    import cv2

    from robohand.recon.track_instruments import crop_frames

    frame = np.zeros((40, 60, 3), np.uint8)
    frame[10:20, 30:50] = 255
    cv2.imwrite(str(tmp_path / "0004.png"), frame)
    (tmp_path / "0004.png").rename(tmp_path / "0004.jpg")      # lossless content under the expected name
    crop = {"origin": [130, 210], "native_size": [20, 10], "image_size": [20, 10]}
    (patch,) = crop_frames(tmp_path, [100, 200, 160, 240], crop, [4])
    assert patch.shape == (10, 20, 3) and (patch == 255).all()


def test_an_instrument_is_held_or_lies_on_the_table():
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from robohand.recon.tool_silhouettes import Pose, instrument_geometry
    from robohand.recon.instrument_common import supported

    model = instrument_geometry("forceps", .18)
    no_hands = SimpleNamespace(vertices=np.full((1, 2, 4, 3), np.nan))
    lying = Pose(np.array([.1, -.1, .005]), Rotation.identity(), 0.)
    floating = Pose(np.array([.1, -.1, .2]), Rotation.identity(), 0.)
    assert supported(model, no_hands, lying, 0)
    assert not supported(model, no_hands, floating, 0)
    hand = np.full((1, 2, 4, 3), np.nan)
    hand[0, 1] = model.world_vertices(floating)[:4] + [0., 0., .02]
    assert supported(model, SimpleNamespace(vertices=hand), floating, 0)
    far = Pose(np.array([1.5, -.1, .005]), Rotation.identity(), 0.)
    assert not supported(model, no_hands, far, 0)
