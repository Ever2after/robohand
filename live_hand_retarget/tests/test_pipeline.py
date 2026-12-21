import json

import mujoco
import numpy as np
import pytest

from robohand.motion.geometry import Camera
from robohand.replay.geometry import camera_rays
from robohand.calibration.intrinsics import SHARED_LENS, edge_roundtrip_error

from live_hand_retarget import mesh_tunnel
from live_hand_retarget.calibration import (ARCHIVED_ESTIMATE, SHARED_ESTIMATE, archived_webcam_lenses, board_layer,
                                            heldout_rms_1080p, resolve_webcam_lenses)
from live_hand_retarget.pose import HandIdentity, LandmarkHold, anchor_pose, draw_hand_landmarks
from live_hand_retarget.multiview import best_frame_group, fuse_landmarks, matching_frame
from live_hand_retarget.remote_mesh import MeshClient
from live_hand_retarget.collision import PINCH_CLEARANCE_M, WIDE_CLEARANCE_M
from live_hand_retarget.retarget import (Goal, MAX_SPREAD_DEG, MIDDLE_SWAY_DEG, MIRROR_SIDE, PINCH_WEIGHT, Retargeter,
                                         _joint_id, mirror_points)
from live_hand_retarget.scene3d import BOX_CORNERS, BOX_FACES, KEY, RobotHand, SHELF, cast, shaded_triangles
from live_hand_retarget.sources import Frame
from live_hand_retarget.stabilize import PoseStabilizer
from live_hand_retarget.tracking import HandObservation, align_view_hands, fuse_hands, next_mesh_hand


def test_existing_webcam_lenses_use_exact_paths_and_validated_archives(tmp_path):
    def write(report, data):
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(data), encoding='utf-8')

    measured = {'width': 3840, 'height': 2160, 'fx': 4200, 'fy': 4200, 'ppx': 1920, 'ppy': 1080, 'coeffs': [0.]*5}
    older = {**measured, 'width': 1920, 'height': 1080, 'fx': 2000, 'fy': 2000, 'ppx': 960, 'ppy': 540}
    write(tmp_path / 'intrinsics_old' / 'intrinsics.json',
          {'device_path': 'usb#old-port', 'created_at': '2026-11-20', 'intrinsics': older})
    write(tmp_path / 'webcam_video_take' / 'rgb4k_4' / 'intrinsics.json',
          {'device_path': 'USB#OLD-PORT', 'created_at': '2026-12-01', 'intrinsics': measured})
    estimate = {**measured, 'fx': 3650, 'fy': 3650}
    cameras = {
        'old_1': {'device_path': 'usb#archived', 'intrinsics': estimate, 'heldout_error_px': {'count': 192, 'rms': .65}},
        'old_2': {'device_path': 'usb#bad-fit', 'intrinsics': estimate, 'heldout_error_px': {'count': 192, 'rms': 4.}},
    }
    write(tmp_path / 'webcam_lens_refit_previous' / 'webcam_lens_estimates.json', {'cameras': cameras})

    lenses = archived_webcam_lenses({'rgb4k_1': ('usb#old-port', 'OBSBOT'),
                                    'rgb4k_2': ('USB#ARCHIVED', 'OBSBOT'),
                                    'rgb4k_3': ('usb#bad-fit', 'OBSBOT'),
                                    'rgb4k_4': ('usb#other', 'OBSBOT')}, tmp_path)
    assert set(lenses) == {'rgb4k_1', 'rgb4k_2'}
    assert lenses['rgb4k_1'][0] == measured
    assert lenses['rgb4k_2'][0] == estimate and ARCHIVED_ESTIMATE in lenses['rgb4k_2'][1]
    assert heldout_rms_1080p(cameras['old_1']) == pytest.approx(.325)


def test_webcam_edge_check_catches_bad_distortion_and_outside_optical_center():
    valid = {'width': 1920, 'height': 1080, 'fx': 2308., 'fy': 2318., 'ppx': 1057., 'ppy': 423.,
             'coeffs': [0.003, .306, -.017, .012, 0.]}
    assert edge_roundtrip_error(valid) < .1
    distorted = {**valid, 'coeffs': [-.049, 1.455, -.017, .012, -6.038]}
    assert edge_roundtrip_error(distorted) > 1.
    assert np.isinf(edge_roundtrip_error({**valid, 'ppy': -284.}))


def test_shared_webcam_profile_is_reused_by_device_path():
    lens = {'width': 1920, 'height': 1080, 'fx': 1744., 'fy': 1744.,
            'ppx': 959.5, 'ppy': 539.5, 'coeffs': [0.] * 5}
    entry = {'device_path': 'usb#shade', 'intrinsics': lens, 'fit_constraints': SHARED_LENS}
    resolved = resolve_webcam_lenses({'rgb4k_4': ('USB#SHADE', 'OBSBOT')}, {'rgb4k_1': entry}, {})
    assert resolved == {'rgb4k_4': (lens, SHARED_ESTIMATE)}


def test_reconnect_reuses_healthy_forward(monkeypatch):
    tunnel = mesh_tunnel.MeshTunnel(18765, 'kakao-b200-gpu-2')
    monkeypatch.setattr(tunnel, 'healthy', lambda: True)

    def unexpected_launch(*args, **kwargs):
        pytest.fail('A healthy forward should be reused')

    monkeypatch.setattr(mesh_tunnel.subprocess, 'Popen', unexpected_launch)
    assert tunnel.reconnect() == 18765


def test_cancelled_reconnect_skips_network(monkeypatch):
    tunnel = mesh_tunnel.MeshTunnel(18765, 'kakao-b200-gpu-2')

    def unexpected_probe():
        pytest.fail('A cancelled MANO request should skip the health probe')

    monkeypatch.setattr(tunnel, 'healthy', unexpected_probe)
    tunnel.cancel()
    with pytest.raises(RuntimeError, match='취소'):
        tunnel.reconnect()


def test_reconnect_starts_api_and_uses_new_forward_port(monkeypatch):
    tunnel = mesh_tunnel.MeshTunnel(18765, 'kakao-b200-gpu-2')
    client = MeshClient('http://127.0.0.1:18765')
    checks = iter((False, True))
    calls = []

    class Connected:
        stdin = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout):
            pass

    def launch(command, **kwargs):
        calls.append(command)
        return Connected()

    monkeypatch.setattr(tunnel, 'healthy', lambda: next(checks))
    monkeypatch.setattr(mesh_tunnel, 'local_port', lambda port: 19001)
    monkeypatch.setattr(mesh_tunnel.subprocess, 'Popen', launch)
    try:
        client.use_port(tunnel.reconnect())
        assert client.connection.port == 19001
        assert '127.0.0.1:19001:127.0.0.1:18765' in calls[0]
        assert 'live_hand_retarget.mesh_service --port 18765' in calls[0][-1]
    finally:
        tunnel.close()
        client.close()


def test_depth_anchor_uses_camera_extrinsics_and_rejects_missing_depth():
    intrinsics = dict(width=32, height=32, fx=30, fy=30, ppx=16, ppy=16)
    extrinsics = np.eye(4)
    extrinsics[:3, 3] = [.1, .2, .3]
    camera = Camera('test', intrinsics, extrinsics, camera_rays(intrinsics))
    pixels = np.tile([16., 16.], (21, 1))
    local = np.zeros((21, 3))
    local[8] = [.01, .02, .03]
    depth = np.full((32, 32), .4, dtype=np.float32)
    points, anchored = anchor_pose(pixels, local, depth, camera)
    assert anchored
    np.testing.assert_allclose(points[0], [.1, .2, .7], atol=1e-6)
    np.testing.assert_allclose(points[8] - points[0], local[8])
    points, anchored = anchor_pose(pixels, local, depth * 0, camera)
    assert not anchored
    np.testing.assert_array_equal(points, local)


def segment_directions(hand):
    return np.array([[(p[s + 1] - p[s]) / np.linalg.norm(p[s + 1] - p[s]) for s in range(3)]
                     for f in range(5) for p in [hand.segment_points(f)]])


@pytest.mark.parametrize('side', ['left', 'right'])
def test_ik_reaches_valid_model_targets_and_respects_joint_limits(side):
    hand = Retargeter(side)
    assert hand.model.nq == 20
    # This target curls the index finger in a verified free configuration.
    hand.data.qpos[4:8] = np.clip(hand.neutral[4:8] + [0., .32, .4, .4], hand.lower[4:8], hand.upper[4:8])
    mujoco.mj_forward(hand.model, hand.data)
    assert hand.collision.feasible(hand.data)
    goal = Goal(segment_directions(hand))
    hand.reset()
    initial = hand.error(goal)
    for _ in range(12):
        error = hand.solve(goal)
    assert error < min(np.deg2rad(1.), initial * .1)
    assert np.all(hand.data.qpos >= hand.lower)
    assert np.all(hand.data.qpos <= hand.upper)


def model_landmarks(hand):
    """MediaPipe-numbered landmarks read off the robot model itself."""
    points = np.zeros((21, 3))
    points[0] = hand.data.xpos[hand.root]
    for finger, first in zip(range(4), (1, 5, 9, 13)):
        points[first:first + 4] = hand.segment_points(finger)
    little = hand.segment_points(4)
    points[17], points[18], points[20] = little[1], little[2], little[3]
    points[19] = .5 * (little[2] + little[3])
    return points


@pytest.mark.parametrize('side', ['left', 'right'])
def test_hybrid_bends_each_joint_like_the_tracked_segments(side):
    reference = Retargeter(side)
    random = np.random.default_rng(0)
    while True:  # a collision-free pose with every joint somewhere inside its range
        qpos = random.uniform(reference.lower, reference.upper) * random.uniform(.2, .8)
        reference.position(qpos)
        if reference.collision.feasible(reference.data):
            break
    goal = Goal(segment_directions(reference))
    hand = Retargeter(side)
    for _ in range(15):
        error = hand.solve(goal)
    assert np.rad2deg(error) < 1.
    flexion = [4 * finger + joint for finger in range(1, 4) for joint in (1, 2, 3)]
    np.testing.assert_allclose(hand.data.qpos[flexion], qpos[flexion], atol=np.deg2rad(1.))


def test_pinch_closes_thumb_and_finger_to_the_collision_clearance():
    reference = Retargeter('right')
    qpos = np.zeros(20)
    qpos[5:8] = np.deg2rad([35., 30., 15.])
    reference.position(qpos)
    goal = Goal(segment_directions(reference),
                pinches=[(1, np.zeros(3), PINCH_WEIGHT)])
    hand = Retargeter('right')
    for _ in range(6):
        hand.solve(goal)
    assert hand.collision.feasible(hand.data)
    assert mujoco.mj_geomDistance(hand.model, hand.data, hand.tips[0], hand.tips[1], .1, None) < .004


def test_hybrid_goal_ignores_hand_placement_and_finds_pinches():
    hand = Retargeter('right')
    qpos = np.zeros(20)
    qpos[5:8] = np.deg2rad([30., 40., 20.])
    hand.position(qpos)
    points = model_landmarks(hand)
    angle = np.deg2rad(50.)
    turn = np.array([[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    moved = (points * .7) @ turn.T + [.3, -.2, .5]   # smaller hand, elsewhere, turned
    first, second = hand.goal(points), hand.goal(moved)
    np.testing.assert_allclose(first.directions, second.directions, atol=1e-9)
    assert first.pinches == [] and second.pinches == []
    pinch = points.copy()
    pinch[4] = pinch[8] + [.005, 0., 0.]              # thumb tip at the index tip
    (finger, _, weight), = hand.goal(pinch).pinches
    assert finger == 1 and weight == PINCH_WEIGHT


@pytest.mark.parametrize('side', ['left', 'right'])
def test_mirror_mode_bends_the_other_robot_hand_like_a_mirror(side):
    """Mirror mode: the mirror image of a tracked hand drives the opposite robot hand into
    the mirror image (y -> -y in the robot frame) of the pose the same-side hand takes."""
    reference = Retargeter(side)
    random = np.random.default_rng(0)
    def links(hand):
        return np.array([p for f in range(5) for p in hand.segment_points(f)])
    for _ in range(3):
        while True:
            reference.position(random.uniform(reference.lower, reference.upper) * random.uniform(.2, .8))
            if reference.collision.feasible(reference.data):
                break
        points = model_landmarks(reference)
        same, mirrored, unmirrored = Retargeter(side), Retargeter(MIRROR_SIDE[side]), Retargeter(MIRROR_SIDE[side])
        for _ in range(15):
            same.update(points)
            mirrored.update(mirror_points(points))
            unmirrored.update(points)
        assert np.abs(links(mirrored) * (1., -1., 1.) - links(same)).max() < .002
        # The other hand's points as they are would bend the robot some other way.
        assert np.abs(links(unmirrored) * (1., -1., 1.) - links(same)).max() > .02


def test_collision_guard_rejects_a_penetrating_target_and_checks_motion():
    hand = Retargeter('right')
    collision_target = .3 * hand.lower + .7 * hand.upper
    hand.position(collision_target)
    assert hand.collision.minimum_distance(hand.data) < -.01
    goal = Goal(segment_directions(hand))
    hand.reset()
    audit = mujoco.MjData(hand.model)
    for _ in range(6):
        before = hand.data.qpos.copy()
        hand.solve(goal)
        assert hand.collision.feasible(hand.data)
        for pose in np.linspace(before, hand.data.qpos, 17):
            audit.qpos[:] = pose
            mujoco.mj_kinematics(hand.model, audit)
            assert hand.collision.minimum_distance(audit) > 0


@pytest.mark.parametrize('side', ['left', 'right'])
def test_retarget_goes_around_instead_of_freezing_at_a_clearance(side):
    """A straight move that first goes closer to another link used to leave the pose
    where it was (frozen in 70-86% of frames on the 2026-12-17 recording); now the
    hand slides around and still only ever moves along a checked straight line."""
    hand = Retargeter(side)
    collision, data = hand.collision, hand.data
    random = np.random.default_rng(7)

    def free_pose():
        while True:
            qpos = random.uniform(hand.lower, hand.upper)
            hand.position(qpos)
            if collision.feasible(data):
                return qpos

    gains = []
    while len(gains) < 4:
        start, stop = free_pose(), free_pose()
        line = collision.safe_transition(data, start, stop)
        if np.allclose(line, stop):
            continue  # the straight move is free: nothing to re-plan
        reached = hand.safe_transition(start, stop)
        assert np.allclose(collision.safe_transition(data, start, reached), reached, atol=1e-6)
        hand.position(reached)
        assert collision.feasible(data)
        gains.append(np.linalg.norm(stop - line) - np.linalg.norm(stop - reached))
    assert min(gains) >= -1e-6 and sum(gain > .05 for gain in gains) >= 3


def test_dual_hand_reference_fallback_and_alternating_mesh_requests():
    intr = dict(width=320, height=240, fx=270, fy=270, ppx=160, ppy=120)
    rgb = np.zeros((240, 320, 3), np.uint8)
    pose = np.eye(4)
    pose[0, 3] = .12
    rays = camera_rays(intr)
    frames = {'a': Frame(1, 1., rgb, None, Camera('a', intr, np.eye(4), rays), True),
              'b': Frame(2, 1.02, rgb, None, Camera('b', intr, pose, rays), True)}
    xyz = np.random.default_rng(7).uniform([0, -.05, .45], [.14, .05, .65], (21, 3))
    right_a = frames['a'].camera.project(xyz)[0], xyz
    right_b = frames['b'].camera.project(xyz)[0], xyz
    left_b = right_b[0] + [30, 0], xyz + [.05, 0, 0]
    result = fuse_hands('a', frames, {'a': {'right': right_a}, 'b': {'left': left_b, 'right': right_b}}, True)
    assert result.hands['left'].slot == 'b'
    assert result.hands['right'].slot == 'a' and result.hands['right'].views == 2
    assert set(result.landmarks_by_view['b'][1]) == {'left', 'right'}
    sent = {}
    assert next_mesh_hand(result.hands, sent, None, 1.1).side == 'left'
    assert next_mesh_hand(result.hands, sent, 'left', 1.1).side == 'right'
    assert next_mesh_hand(result.hands, sent, 'right', 1.1) is None
    assert next_mesh_hand(result.hands, {}, None, 1.5) is None


def test_one_hand_keeps_its_side_during_two_classifier_flips():
    identity = HandIdentity()
    local = np.zeros((21, 3))
    for index, side in enumerate(('left', 'right', 'right', 'left')):
        pixels = np.tile([120. + index * 8, 150.], (21, 1))
        hands = identity.update([(.99, side, pixels, local)], 1000 + 67 * index, (360, 640, 3))
        assert set(hands) == {'left'}
        assert hands['left'][0] is pixels


def test_both_hands_keep_their_side_when_labels_swap_during_motion():
    identity = HandIdentity()
    local = np.zeros((21, 3))
    for index, (left_x, right_x) in enumerate(((145, 259), (173, 231), (194, 210), (222, 182), (250, 154))):
        left = np.column_stack((np.linspace(-12, 12, 21) + left_x, np.full(21, 140.)))
        right = np.column_stack((np.linspace(12, -12, 21) + right_x, np.full(21, 150.)))
        labels = ('right', 'left') if index in (2, 3) else ('left', 'right')
        hands = identity.update([(.92, labels[1], right, local), (.91, labels[0], left, local)],
                                1000 + 60 * index, (360, 640, 3))
        assert set(hands) == {'left', 'right'}
        assert hands['left'][0] is left and hands['right'][0] is right


def test_distant_opposite_hand_confirms_before_replacing_the_visible_hand():
    identity = HandIdentity()
    left = np.tile([90., 140.], (21, 1))
    right = np.tile([480., 140.], (21, 1))
    local = np.zeros((21, 3))
    shape = (360, 640, 3)
    assert set(identity.update([(.9, 'left', left, local)], 1000, shape)) == {'left'}
    assert not identity.update([(.9, 'right', right, local)], 1060, shape)
    assert not identity.update([(.9, 'right', right, local)], 1120, shape)
    assert set(identity.update([(.9, 'right', right, local)], 1180, shape)) == {'right'}
    assert not identity.update([], 1260, shape)
    assert set(identity.update([(.9, 'left', right, local)], 1600, shape)) == {'left'}


def test_ambiguous_overlapping_palms_do_not_reassign_established_sides():
    identity = HandIdentity()
    left = np.tile([260., 150.], (21, 1))
    right = np.tile([280., 150.], (21, 1))
    local = np.zeros((21, 3))
    size = (360, 640, 3)
    identity.update([(.9, 'left', left, local), (.9, 'right', right, local)], 1000, size)
    overlap = (left + right) / 2
    assert not identity.update([(.9, 'right', overlap, local), (.9, 'left', overlap, local)], 1060, size)
    result = identity.update([(.9, 'right', left, local), (.9, 'left', right, local)], 1120, size)
    assert result['left'][0] is left and result['right'][0] is right


def test_camera_switch_recovers_handedness_from_recent_calibrated_pose():
    intr = dict(width=320, height=240, fx=270, fy=270, ppx=160, ppy=120)
    rgb = np.zeros((240, 320, 3), np.uint8)
    pose = np.eye(4)
    pose[0, 3] = .12
    primary = Frame(1, 1., rgb, None, Camera('primary', intr, np.eye(4), camera_rays(intr)), True)
    alternate = Frame(2, 1.06, rgb, None, Camera('alternate', intr, pose, camera_rays(intr)), True)
    points = np.random.default_rng(8).uniform([0., -.04, .45], [.06, .04, .55], (21, 3))
    before = HandObservation('a', primary, 'left', primary.camera.project(points)[0], points, True)
    pixels = alternate.camera.project(points)[0]
    detected = {'right': (pixels, points)}
    aligned = align_view_hands(alternate, detected, [{'left': before}])
    assert set(aligned) == {'left'} and aligned['left'][0] is pixels
    alternate.timestamp = 1.4
    assert align_view_hands(alternate, detected, [{'left': before}]) is detected


def test_stabilizer_holds_through_a_camera_switch_and_expires_the_pose():
    stabilizer = PoseStabilizer()
    points = np.random.default_rng(27).uniform(-.05, .05, (21, 3))
    frame = Frame(0, 1., None, None, None, True)
    hand = HandObservation('d435_2', frame, 'left', None, points, True)
    assert stabilizer.update({'left': hand}, 1.)['left'] is hand

    alternate = Frame(1, 1.07, None, None, None, True)
    jump = HandObservation('d435_1', alternate, 'left', None, points + [.42, 0., 0.], True)
    assert stabilizer.update({'left': jump}, 1.07)['left'] is hand
    assert stabilizer.update({'left': jump}, 1.10)['left'] is hand
    unanchored = HandObservation('rgb4k_1', Frame(2, 1.14, None, None, None, True),
                                 'left', None, points, False)
    assert stabilizer.update({'left': unanchored}, 1.14)['left'] is hand
    assert stabilizer.update({}, 1.21) == {}
    assert stabilizer.update({'left': jump}, 1.28) == {}


def test_stabilizer_follows_motion_and_requires_consistency_for_large_steps():
    stabilizer = PoseStabilizer()
    points = np.random.default_rng(27).uniform(-.05, .05, (21, 3))

    def update(time, dx, finger=0.):
        moved = points + [dx, 0., 0.]
        moved[8, 2] += finger
        frame = Frame(round(time * 1000), time, None, None, None, True)
        hand = HandObservation('d435_2', frame, 'right', None, moved, True)
        return stabilizer.update({'right': hand}, time)['right']

    update(1., 0.)
    moving = update(1.067, .034, .08)
    assert .024 < moving.points[0, 0] - points[0, 0] <= .034
    assert abs(moving.points[8, 2] - points[8, 2]) < .04
    assert update(1.134, .21) is moving
    assert update(1.200, -.20) is moving
    confirmed = update(1.233, -.19)
    assert confirmed.points[0, 0] < points[0, 0] - .16


def test_calibrated_pair_fuses_points_and_rejects_time_skew():
    intr = dict(width=320, height=240, fx=270, fy=270, ppx=160, ppy=120)
    rays = camera_rays(intr)
    right = np.eye(4)
    right[0, 3] = .15
    rgb = np.zeros((240, 320, 3), np.uint8)
    a = Frame(1, 1.0, rgb, None, Camera('left', intr, np.eye(4), rays), True)
    b = Frame(2, 1.02, rgb, None, Camera('right', intr, right, rays), True)
    stale = Frame(3, 1.08, rgb, None, b.camera, True)
    assert matching_frame(a, [stale, b]) is b
    assert matching_frame(a, [stale]) is None
    xyz = np.random.default_rng(5).uniform([-.06, -.06, .48], [.07, .07, .55], (21, 3))
    auv, _ = a.camera.project(xyz)
    buv, _ = b.camera.project(xyz)
    points, targets, views = fuse_landmarks(a, [(b, buv)], auv, xyz, anchored=True)
    assert views == 2
    # OpenCV remap quantizes subpixel coordinates when interpolating the ray table.
    np.testing.assert_allclose(points, xyz, atol=.00025)
    np.testing.assert_allclose(targets[:, :3], xyz, atol=.00025)
    np.testing.assert_allclose(targets[:, 3], 1.)


def test_six_camera_fusion_prefers_supported_frame_group():
    intr = dict(width=320, height=240, fx=270, fy=270, ppx=160, ppy=120)
    rays = camera_rays(intr)
    rgb = np.zeros((240, 320, 3), np.uint8)
    xyz = np.random.default_rng(6).uniform([-.04, -.04, .48], [.04, .04, .55], (21, 3))
    frames = []
    views = []
    for i in range(6):
        pose = np.eye(4)
        pose[:2, 3] = [.08 * np.cos(i), .08 * np.sin(i)]
        camera = Camera(str(i), intr, pose, rays)
        frame = Frame(i, 1.0 + .003 * i, rgb, None, camera, True)
        frames.append(frame)
        views.append((frame, camera.project(xyz)[0]))
    histories = {str(i): [frame] for i, frame in enumerate(frames)}
    histories['0'].append(Frame(7, 1.1, rgb, None, frames[0].camera, True))
    primary, others = best_frame_group('0', histories, None, 1.12)
    assert primary is frames[0] and len(others) == 5
    _, _, count = fuse_landmarks(primary, views[1:], views[0][1], xyz, anchored=True)
    assert count == 6


def test_calibrated_overlay_draws_only_board_grid():
    intr = dict(width=320, height=240, fx=270, fy=270, ppx=160, ppy=120,
                model='none', coeffs=[0.] * 5)
    world_from_camera = np.eye(4)
    world_from_camera[2, 3] = -.55
    camera = Camera('test', intr, world_from_camera, None)
    size = (320, 240)
    image, mask = board_layer(camera, {'squares': (7, 5), 'square_m': .025}, size)
    colors = image[mask > 0].astype(int)
    assert len(colors) > 1000
    assert np.all(colors[:, 0] >= colors[:, 1]) and np.all(colors[:, 1] >= colors[:, 2])


def test_hand_overlay_skips_missing_or_outside_points():
    image = np.zeros((100, 100, 3), np.uint8)
    points = np.full((21, 2), np.nan)
    points[[0, 1, 2]] = [[30., 60.], [60., 60.], [-10., 60.]]
    overlay = draw_hand_landmarks(image, points)
    assert overlay[60, 45, 1] > 0
    assert not overlay[:, :20].any()
    assert not image.any()


def test_camera_overlay_keeps_a_lost_hand_for_a_second_then_drops_it():
    hand = np.full((21, 2), np.nan)
    hand[:6] = [[100., 200.], [120., 180.], [140., 160.], [100., 120.], [80., 110.], [60., 130.]]
    other = hand + [400., 0.]
    hold = LandmarkHold()
    hold.add('a', 10., {'left': hand, 'right': other}, (640, 480))
    # A detection that only found one hand, then none: the other keeps its last place.
    hold.add('a', 10.1, {'right': other + 5}, (640, 480))
    shown = hold.recent('a', 10.9, (640, 480))
    assert set(shown) == {'left', 'right'}
    np.testing.assert_allclose(shown['left'][0], hand)
    np.testing.assert_allclose(shown['right'][0], other + 5)
    assert set(hold.recent('a', 11.05, (640, 480))) == {'right'}
    assert hold.recent('a', 11.2, (640, 480)) == {}
    # An older result never replaces a newer one; a view of another size gets scaled pixels.
    hold.add('b', 20., {'left': hand}, (640, 480), projected=True)
    hold.add('b', 19.9, {'left': other}, (640, 480))
    pixels, projected = hold.recent('b', 20.5, (1280, 960))['left']
    np.testing.assert_allclose(pixels, hand * 2)
    assert projected
    # The same hand labelled the other side replaces the held one instead of doubling it.
    hold.add('b', 20.1, {'right': hand + 3}, (640, 480))
    assert set(hold.recent('b', 20.5, (640, 480))) == {'right'}
    hold.clear()
    assert hold.recent('b', 20.5, (640, 480)) == {}


@pytest.mark.parametrize('side', ['left', 'right'])
def test_fingers_spread_but_never_converge_on_the_middle_finger(side):
    robot = Retargeter(side)
    model, data = robot.model, mujoco.MjData(robot.model)

    def tip_gap(finger, angle):
        data.qpos[:] = 0.
        data.qpos[model.jnt_qposadr[_joint_id(model, finger, 1)]] = angle
        mujoco.mj_kinematics(model, data)
        return np.linalg.norm(data.xpos[model.body(f'link_{finger}_4').id] - data.xpos[model.body('link_3_4').id])

    for finger in (2, 4):
        low, high = model.jnt_range[_joint_id(model, finger, 1)]
        assert min(low, high) <= 0 <= max(low, high)
        assert tip_gap(finger, low) >= tip_gap(finger, 0.) - 1e-9 and tip_gap(finger, high) >= tip_gap(finger, 0.) - 1e-9
        assert max(abs(low), abs(high)) <= np.deg2rad(MAX_SPREAD_DEG[finger]) + 1e-9
    assert np.all(np.abs(model.jnt_range[_joint_id(model, 3, 1)]) <= np.deg2rad(MIDDLE_SWAY_DEG) + 1e-9)


def test_clearance_is_wider_where_the_hand_has_room():
    collision = Retargeter('right').collision
    model = collision.model
    names = [tuple(sorted(model.body(model.geom_bodyid[g]).name for g in pair))
             for pair in zip(collision.first, collision.second)]
    clearance = dict(zip(names, collision.pair_clearance))
    assert clearance[('link_2_1', 'link_3_1')] == pytest.approx(.0015)       # side by side, 2.1 mm apart at 0 deg
    assert clearance[('link_1_3', 'link_5_4')] == pytest.approx(WIDE_CLEARANCE_M)
    assert clearance[('link_1_4', 'link_2_4')] == pytest.approx(PINCH_CLEARANCE_M)


def test_workspace_robot_hand_stands_on_its_mount_and_moves_its_links():
    """The 3D workspace draws each link of a hand at mount @ (its pose in the model)."""
    robot = Retargeter('right', clearance=None)
    mount = np.eye(4)
    mount[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]       # yaw 90: palm (+x) toward +y
    mount[:3, 3] = [.24, -.45, SHELF[3] + .027]
    hand = RobotHand(robot.model, mount)
    tip = hand.geoms.index(robot.tips[2])                    # middle fingertip
    def tip_in_board(qpos):
        robot.position(qpos)
        return mount[:3, :3] @ robot.data.geom_xpos[robot.tips[2]] + mount[:3, 3]
    straight = tip_in_board(np.zeros(robot.model.nq))
    np.testing.assert_allclose(hand.matrices[tip].T[:3, 3], straight, atol=1e-6)
    assert straight[2] > SHELF[3] + .25                      # fingers up, about 28 cm above the flange
    bent = np.zeros(robot.model.nq)
    bent[robot.model.joint('joint_3_2').qposadr[0]] = 1.
    assert hand.pose(bent) and not hand.pose(bent.copy())    # redraw only for a new pose
    moved = tip_in_board(bent)
    np.testing.assert_allclose(hand.matrices[tip].T[:3, 3], moved, atol=1e-6)
    assert moved[1] - straight[1] > .05                      # the finger bends toward the operator


def test_workspace_light_comes_from_one_key_and_casts_away_from_it():
    """Faces toward the key are brightest, a mirrored mesh shades the same, and shadows fall away."""
    def faces(vertices):
        points, colors = shaded_triangles(vertices.astype(np.float32), BOX_FACES, (.8, .8, .8))
        centers = points.reshape(-1, 3, 3).mean(axis=1)
        return lambda axis, sign: colors[::3][sign * centers[:, axis] > .09].mean()
    box, mirrored = faces(BOX_CORNERS * .1), faces(BOX_CORNERS * [-.1, .1, .1])
    top, toward, away, bottom = box(2, 1), box(1, 1), box(1, -1), box(2, -1)   # operator at +y
    assert top > toward > away > bottom > .2                 # soft on the dark side, never black
    for axis, sign in ((2, 1), (1, 1), (1, -1), (2, -1)):
        np.testing.assert_allclose(mirrored(axis, sign), box(axis, sign), atol=1e-6)
    shadow = cast((0., 0.), .3)
    assert shadow @ KEY[:2] < 0 and np.isclose(np.linalg.norm(shadow), .3 * np.linalg.norm(KEY[:2]) / KEY[2])
