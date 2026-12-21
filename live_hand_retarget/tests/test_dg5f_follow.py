import json
import struct
import time

import mujoco
import numpy as np
import pytest

from live_hand_retarget.dg5f_follow import (BACKOFF, CONTACT_MA, ContactRelief, FOLLOW_GAINS, Follower, JointMap,
                                            MOTOR_LIMIT_MA, PAUSE_SECONDS, RETRY_MAX_SECONDS, RETRY_SECONDS,
                                            TOTAL_LIMIT_MA, mount_pose)
from live_hand_retarget.dg5f_io import DURATIONS, FACTORY_GAINS, GAIN_MODE, Gains, HOSTS, OperatorHand, SYSTEM, TARGETS


@pytest.fixture(scope='module')
def mapping():
    return JointMap.load(path=None)


class FakeHand:
    """Minimal register model of the DG-5F-M Operator Mode."""

    def __init__(self, start_deg=2.5, product=0x5F22):
        self.product = product
        self.holding = np.zeros(600, dtype=int)
        self.holding[DURATIONS:DURATIONS + 20] = 300
        self.holding[443] = 1
        self.holding[GAIN_MODE:GAIN_MODE + 81] = FACTORY_GAINS.registers()
        self.position = np.full(20, int(start_deg * 10))
        self.current = np.zeros(20, dtype=int)
        self.writes = []

    def read(self, function, address, count):
        if function == 4:
            data = np.zeros(120, dtype=int)
            data[0], data[1] = self.product, 0x0300
            data[6:26] = self.position
            data[26:46] = self.current
            return data[address:address + count]
        return self.holding[address:address + count].copy()

    def feedback(self):
        return OperatorHand.feedback(self)

    def running(self):
        return OperatorHand.running(self)

    def error_code(self):
        return OperatorHand.error_code(self)

    def prepare_position_control(self):
        OperatorHand.prepare_position_control(self)

    def gains(self):
        return OperatorHand.gains(self)

    def set_gains(self, gains):
        OperatorHand.set_gains(self, gains)

    def set_durations(self, ms):
        self.write_many(DURATIONS, [ms] * 20)

    def targets(self, ticks):
        self.write_many(TARGETS, ticks)

    def system(self, enabled):
        self.write(SYSTEM, int(enabled))

    def write(self, address, value):
        self.holding[address] = value
        self.writes.append((address, (value,)))

    def write_many(self, address, values):
        values = tuple(int(v) for v in values)
        self.holding[address:address + len(values)] = values
        self.writes.append((address, values))
        if address == TARGETS and self.holding[SYSTEM]:
            self.position = np.array(values)  # an ideal servo

    def close(self):
        pass


def wait_for(condition, timeout=2.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(.01)
    raise AssertionError('timed out')


def test_ticks_use_motor_order_limits_and_mapping(mapping):
    qpos = np.zeros(20)
    qpos[mapping.order[5]] = np.deg2rad(30.)    # motor 6: index joint 2
    qpos[mapping.order[0]] = np.deg2rad(500.)   # beyond the model limit
    ticks = mapping.ticks(qpos)
    assert ticks[5] == 300
    assert ticks[0] == round(np.rad2deg(mapping.upper[0]) * 10)
    flipped = JointMap.__new__(JointMap)
    flipped.__dict__.update(mapping.__dict__, signs=-np.ones(20), zeros=np.full(20, 10.))
    assert flipped.ticks(qpos)[5] == 100 - 300
    np.testing.assert_allclose(flipped.model_degrees(flipped.ticks(qpos))[5], 30.)


def test_follow_seeds_current_pose_then_streams_and_holds(mapping):
    hand = FakeHand()
    follower = Follower('fake', mapping=mapping, acquire_seconds=0, connect=lambda _: hand, rate_hz=100)
    try:
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        # First target write equals the measured pose, before the servo turns on.
        first = next(i for i, (address, _) in enumerate(hand.writes) if address == TARGETS)
        servo = next(i for i, (address, values) in enumerate(hand.writes) if address == SYSTEM and values == (1,))
        assert first < servo
        assert hand.writes[first][1] == (25,) * 20

        qpos = np.zeros(20)
        qpos[mapping.order[5]] = np.deg2rad(40.)
        follower.submit(qpos)
        wait_for(lambda: hand.holding[TARGETS + 5] == 400)
        # Large changes arrive through a few speed-limited steps.
        qpos[mapping.order[5]] = np.deg2rad(90.)
        follower.submit(qpos)
        wait_for(lambda: hand.holding[TARGETS + 5] == 900)
        steps = {values[5] for address, values in hand.writes if address == TARGETS}
        assert len(steps & set(range(401, 900))) >= 2

        # Stale input is not replayed; the last target is held.
        follower.submit(np.zeros(20), timestamp=time.monotonic() - 5)
        time.sleep(.1)
        assert hand.holding[TARGETS + 5] == 900

        follower.stop()
        wait_for(lambda: not follower.snapshot()['following'])
        follower.submit(np.zeros(20))
        time.sleep(.1)
        assert hand.holding[TARGETS + 5] == 900 and hand.holding[SYSTEM] == 1

        follower.servo_off()
        wait_for(lambda: hand.holding[SYSTEM] == 0)
    finally:
        follower.close()


def test_start_restores_position_mode_and_short_durations(mapping):
    hand = FakeHand()
    hand.holding[389] = 1  # current control
    hand.holding[2] = 1    # teach
    follower = Follower('fake', mapping=mapping, acquire_seconds=0, connect=lambda _: hand, rate_hz=100, duration_ms=90)
    try:
        follower.start()
        wait_for(lambda: hand.holding[389] == 0 and hand.holding[2] == 0)
        wait_for(lambda: np.all(hand.holding[DURATIONS:DURATIONS + 20] == 90), timeout=3.)
    finally:
        follower.close()
    assert hand.holding[SYSTEM] == 0  # closing the window turns the servo off


def test_operator_target_packet():
    sent = []

    class Socket:
        def sendall(self, data):
            sent.append(data)

    hand = OperatorHand.__new__(OperatorHand)
    hand.socket, hand.sequence = Socket(), 0
    hand.request = lambda function, payload: (sent.append((function, payload)), payload[:4])[1]
    hand.targets(np.arange(-10, 10) * 100)
    function, payload = sent[0]
    assert function == 16
    assert struct.unpack('>HHB20h', payload) == (TARGETS, 20, 40, *np.clip(np.arange(-10, 10) * 100, -1800, 1800))


def test_stuck_finger_stops_pushing_and_resumes_when_pose_backs_off():
    relief = ContactRelief()
    measured = np.zeros(20, dtype=int)
    commanded = np.zeros(20, dtype=int)
    commanded[5] = 400                        # index joint 2 wants 40 deg, stuck at 0
    desired = commanded.copy()
    current = np.zeros(20, dtype=int)
    current[5] = CONTACT_MA + 20              # the motor pushes
    ticks, events = relief.update(0., desired, commanded, measured, current)
    assert np.array_equal(ticks, desired) and not events
    ticks, events = relief.update(.2, desired, commanded, measured, current)
    assert np.array_equal(ticks, desired)     # not yet: needs 0.4 s
    ticks, events = relief.update(.65, desired, commanded, measured, current)
    assert relief.held == [1] and events[0][:2] == ('contact', 1) and 'contact index' in events[0][2]
    assert ticks[5] == -BACKOFF and np.array_equal(ticks[4:8:2], [0, 0])
    np.testing.assert_array_equal(np.delete(ticks, range(4, 8)), np.delete(desired, range(4, 8)))
    # Still pushing into the contact: hold.
    ticks, events = relief.update(1., desired, ticks, measured, current)
    assert relief.held == [1] and ticks[5] == -BACKOFF
    # The human opens the finger: follow again.
    desired[5] = 0
    ticks, events = relief.update(1.1, desired, ticks, measured, current)
    assert relief.held == [] and 'release index' in events[0][2] and ticks[5] == 0


def test_moving_or_small_lag_is_not_contact():
    relief = ContactRelief()
    commanded = np.full(20, 300)
    for step in range(10):
        measured = np.full(20, 20 * step)       # moving 2 deg per cycle
        ticks, events = relief.update(step * .1, commanded, commanded, measured, np.zeros(20))
    assert not events and relief.held == []
    commanded = np.full(20, 50)               # 5 deg lag, standing still
    for step in range(10):
        ticks, events = relief.update(1 + step * .1, commanded, commanded, np.zeros(20, int), np.zeros(20))
    assert not events
    commanded = np.full(20, 200)              # 20 deg short and still, but the motor barely pushes
    for step in range(10):
        ticks, events = relief.update(2 + step * .1, commanded, commanded, np.zeros(20, int), np.full(20, 15))
    assert not events and relief.held == []


def test_timeout_reconnects_and_keeps_following(mapping):
    hands = [FakeHand(), FakeHand()]
    failed = []

    def flaky_feedback(hand=hands[0]):
        if hand.holding[0] and hand.holding[7 + 5] == 400 and not failed:
            failed.append(True)
            raise TimeoutError('timed out')
        return OperatorHand.feedback(hand)

    hands[0].feedback = flaky_feedback
    pool = iter(hands)
    follower = Follower('fake', mapping=mapping, acquire_seconds=0, connect=lambda _: next(pool), rate_hz=50)
    try:
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        qpos = np.zeros(20)
        qpos[mapping.order[5]] = np.deg2rad(40.)
        follower.submit(qpos)
        wait_for(lambda: failed)
        # The second connection is seeded and the (still streamed) target is sent again.
        wait_for(lambda: follower.submit(qpos) or (hands[1].holding[SYSTEM] == 1
                                                   and hands[1].holding[TARGETS + 5] == 400), timeout=4.)
        assert follower.snapshot()['following']
    finally:
        follower.close()


def test_waits_for_a_restarting_controller(mapping):
    """A controller restart drops the link for seconds: keep retrying, then resume."""
    hands = [FakeHand(), FakeHand()]
    attempts = []

    def connect(_):
        attempts.append(time.monotonic())
        if len(attempts) == 1:
            return hands[0]
        if len(attempts) <= 4:
            raise OSError(10065, 'host unreachable')
        return hands[1]

    def dead_feedback():
        if hands[0].holding[TARGETS + 5] == 400:
            raise TimeoutError('timed out')
        return OperatorHand.feedback(hands[0])

    hands[0].feedback = dead_feedback
    follower = Follower('fake', mapping=mapping, acquire_seconds=0, connect=connect, rate_hz=50)
    try:
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        qpos = np.zeros(20)
        qpos[mapping.order[5]] = np.deg2rad(40.)
        wait_for(lambda: follower.submit(qpos) or (hands[1].holding[SYSTEM] == 1
                                                   and hands[1].holding[TARGETS + 5] == 400), timeout=6.)
        assert len(attempts) == 5 and follower.snapshot()['following']
    finally:
        follower.close()


def test_gain_registers_follow_the_manual():
    registers = Gains(p=2., d=3., i=.01, i_limit=10.).registers()
    assert len(registers) == 81 and registers[0] == 1                       # PID mode
    assert registers[1:21] == [20] * 20 and registers[21:41] == [30] * 20   # P x10, D x10
    assert registers[41:61] == [10] * 20 and registers[61:81] == [1000] * 20  # I x1000, I limit x100
    assert FACTORY_GAINS.registers()[:2] == [0, 10] and FACTORY_GAINS.registers()[21] == 30
    assert Gains.from_registers(registers) == (Gains(2., 3., .01, 10.), 1, True)


def test_start_applies_follow_gains_and_panel_can_restore_factory(mapping):
    hand = FakeHand()
    follower = Follower('fake', mapping=mapping, acquire_seconds=0, connect=lambda _: hand, rate_hz=100)
    try:
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        assert hand.gains() == (FOLLOW_GAINS, 1, True)
        gains_write = next(i for i, (address, _) in enumerate(hand.writes) if address == GAIN_MODE)
        servo = next(i for i, (address, values) in enumerate(hand.writes) if address == SYSTEM and values == (1,))
        assert gains_write < servo
        follower.set_gains(FACTORY_GAINS)
        wait_for(lambda: hand.gains() == (FACTORY_GAINS, 0, True))
    finally:
        follower.close()


def test_home_stops_following_and_moves_every_joint_to_zero(mapping):
    hand = FakeHand(start_deg=100.)
    follower = Follower('fake', mapping=mapping, acquire_seconds=0, connect=lambda _: hand, rate_hz=100)
    try:
        start = time.monotonic()
        follower.home()  # connects and turns the servo on by itself
        wait_for(lambda: hand.holding[SYSTEM] == 1 and np.all(hand.holding[TARGETS:TARGETS + 20] == 0), timeout=4.)
        # 100 deg at 60 deg/s (slower than following), in many small checked steps.
        assert time.monotonic() - start >= 1.4
        steps = [values[5] for address, values in hand.writes if address == TARGETS]
        assert len(steps) >= 10 and np.all(np.diff(steps[1:]) <= 0)
        wait_for(lambda: follower.snapshot()['status'].startswith('초기 자세(0°)'))
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        follower.home()
        wait_for(lambda: not follower.snapshot()['following'])
        follower.submit(np.full(20, .3))
        time.sleep(.1)
        assert np.all(hand.holding[TARGETS:TARGETS + 20] == 0)
    finally:
        follower.close()


def test_one_motor_over_the_limit_backs_its_finger_off_at_once():
    relief = ContactRelief()
    commanded = np.zeros(20, dtype=int)
    commanded[0] = 710                        # thumb 1 sent 71 deg ...
    measured = np.zeros(20, dtype=int)
    measured[0] = 540                         # ... stopped at 54 deg against the palm
    current = np.zeros(20, dtype=int)
    current[0] = MOTOR_LIMIT_MA + 640
    events = relief.overcurrent(0., commanded, measured, current)
    assert [kind for kind, _, _ in events] == ['overcurrent'] and relief.held == [0]
    ticks, _ = relief.update(0., commanded, commanded, measured, current)
    assert ticks[0] == 540 - BACKOFF and np.all(ticks[4:] == 0)
    # A motor at its target is not pushing anything, whatever its current.
    relief = ContactRelief()
    assert relief.overcurrent(0., measured, measured, current) == [] and relief.held == []


def test_whole_hand_over_current_freezes_then_follows_slowly(mapping):
    hand = FakeHand()
    follower = Follower('fake', mapping=mapping, acquire_seconds=0, connect=lambda _: hand, rate_hz=100)
    try:
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        hand.current[:] = TOTAL_LIMIT_MA // 20 + 5
        qpos = np.zeros(20)
        qpos[mapping.order[5]] = np.deg2rad(60.)
        follower.submit(qpos)
        wait_for(lambda: '과전류' in follower.snapshot()['status'])
        frozen = hand.holding[TARGETS + 5]
        hand.current[:] = 0
        follower.submit(qpos)
        time.sleep(PAUSE_SECONDS * .5)
        assert hand.holding[TARGETS + 5] == frozen
        start = time.monotonic()
        wait_for(lambda: follower.submit(qpos) or hand.holding[TARGETS + 5] == 600, timeout=4.)
        # After the pause the remaining move runs at the soft speed (60 deg/s), not 90.
        assert time.monotonic() - start >= PAUSE_SECONDS * .5 + (600 - frozen) / 600 * .8
    finally:
        follower.close()


def test_one_finger_over_the_hand_limit_holds_only_that_finger(mapping):
    """19:24 run: the left thumb alone drew 700-940 mA (hand total 1.0-1.2 A), stopped short of
    its target. Only the thumb backs off; the other fingers keep following, with no whole-hand pause."""
    hand = FakeHand()
    write_many = hand.write_many

    def blocked_thumb(address, values):
        write_many(address, values)
        if address == TARGETS:
            hand.position[0] = min(hand.position[0], 200)   # thumb 1 stops at 20 deg (contact)
            hand.current[0] = 900 if values[0] > 200 else 0  # and draws 900 mA while pushed into it
            hand.current[8] = 150
    hand.write_many = blocked_thumb
    follower = Follower('fake', mapping=mapping, acquire_seconds=0, connect=lambda _: hand, rate_hz=100)
    try:
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        qpos = np.zeros(20)
        qpos[mapping.order[0]] = np.deg2rad(40.)    # thumb 1 asked for 40 deg
        follower.submit(qpos)
        wait_for(lambda: follower.snapshot()['held'] == ['엄지'])
        assert hand.holding[TARGETS] == 200 - BACKOFF        # 3 deg back from the contact
        qpos[mapping.order[5]] = np.deg2rad(60.)    # meanwhile the index keeps following
        wait_for(lambda: follower.submit(qpos) or hand.holding[TARGETS + 5] == 600, timeout=2.)
        state = follower.snapshot()
        assert '과전류로 잠시 멈춤' not in state['status'] and state['held'] == ['엄지']
        assert hand.holding[TARGETS] == 200 - BACKOFF
    finally:
        follower.close()


def test_a_retry_that_is_stopped_again_waits_longer():
    relief = ContactRelief()
    measured, current = np.zeros(20, dtype=int), np.zeros(20, dtype=int)
    goal = np.zeros(20, dtype=int)
    goal[1] = -400
    current[1] = 900
    waits, now = [], 0.
    for _ in range(4):
        event, freeze = relief.hand_overcurrent(now, goal, measured, current)
        waits.append(relief.hold[0][3])
        assert event is not None and not freeze and relief.held == [0]
        assert relief.hand_overcurrent(now + .2, goal, measured, current) == (None, False)
        assert relief.hand_overcurrent(now + .6, goal, measured, current) == (None, True)
        now += waits[-1]
        relief.update(now, goal, goal, measured, current)   # retry
        assert relief.held == []
    assert waits == [RETRY_SECONDS, 2 * RETRY_SECONDS, 4 * RETRY_SECONDS, RETRY_MAX_SECONDS]
    # Spread over the hand: no single finger to blame, so the whole hand has to stop.
    assert ContactRelief().hand_overcurrent(0., goal, measured, np.full(20, 45)) == (None, True)


def test_distal_joints_never_bend_backward(mapping):
    from live_hand_retarget.retarget import FLEXION_ONLY, Retargeter
    for side in ('right', 'left'):
        model = Retargeter(side, clearance=None).model
        names = [model.joint(i).name for i in range(model.njnt)]
        for finger, joint in FLEXION_ONLY:
            name, = [n for n in names if n.endswith(f'_{finger}_{joint}')]
            lower, upper = np.round(np.rad2deg(model.jnt_range[model.joint(name).id]), 1)
            assert (lower, upper) == ((-90., 0.) if side == 'left' and finger == 1 else (0., 90.))
    motors = [finger * 4 + joint for finger in range(5) for joint in (2, 3)]  # j3, j4 of each finger
    ticks = mapping.ticks(np.full(20, np.deg2rad(-40.)))
    assert np.all(ticks[motors] == 0)
    # A hold 3 deg behind a joint resting at 0 is not sent; a joint seeded bent back
    # (limp pose after a restart) may stay there and only move forward.
    held = np.zeros(20, dtype=int)
    held[motors] = -BACKOFF
    assert np.all(mapping.clip_ticks(held, allow=np.zeros(20, int))[motors] == 0)
    seeded = np.zeros(20, dtype=int)
    seeded[motors] = -850
    assert np.all(mapping.clip_ticks(held * 0 - 900, allow=seeded)[motors] == -850)


def test_left_hand_follows_with_its_own_map_and_address():
    mapping = JointMap.load('left', path=None)
    hand = FakeHand(product=0x5F12)
    addresses = []
    follower = Follower(side='left', mapping=mapping, connect=lambda host: addresses.append(host) or hand,
                        rate_hz=100, acquire_seconds=0)
    try:
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        assert addresses == [HOSTS['left']]
        qpos = np.zeros(20)
        qpos[mapping.order[2]] = np.deg2rad(-30.)  # left thumb joint 3 flexes negative
        follower.submit(qpos)
        wait_for(lambda: hand.holding[TARGETS + 2] == -300)
        qpos[mapping.order[2]] = np.deg2rad(30.)   # bending it backward is refused
        follower.submit(qpos)
        wait_for(lambda: hand.holding[TARGETS + 2] == 0)
    finally:
        follower.close()


def test_swapped_cables_are_refused():
    right_hand = FakeHand(product=0x5F22)
    follower = Follower(side='left', mapping=JointMap.load('left', path=None), connect=lambda _: right_hand,
                        rate_hz=100, acquire_seconds=0)
    try:
        follower.start()
        wait_for(lambda: '오른손' in follower.snapshot()['status'])
        time.sleep(.1)
        state = follower.snapshot()
        assert not state['following'] and not state['connected']
        assert not any(address in (SYSTEM, TARGETS) for address, _ in right_hand.writes)
    finally:
        follower.close(servo_off=False)


def test_side_map_overrides_the_shared_one(tmp_path):
    path = tmp_path / 'mount.json'
    path.write_text(json.dumps({'motor_signs': [1] * 20, 'motor_zero_deg': [0] * 20,
                                'left': {'motor_zero_deg': [5] * 20}}))
    assert JointMap.load('left', path=path).zeros[0] == 5
    assert JointMap.load('right', path=path).zeros[0] == 0
    with pytest.raises(ValueError):
        Follower(side='left', mapping=JointMap.load('right', path=None), connect=lambda _: None)


def test_each_hand_has_its_own_mount_in_the_board_frame(tmp_path):
    path = tmp_path / 'mount.json'
    path.write_text(json.dumps({'motor_signs': [1] * 20,
                                'left': {'base_xyz_m': [-.085, -.455, .345], 'base_rpy_deg': [0, 0, 90]},
                                'right': {'base_xyz_m': [.24, -.45, .345], 'base_rpy_deg': [0, 0, 90]}}))
    left, right = mount_pose('left', path), mount_pose('right', path)
    np.testing.assert_allclose(right[:3, 3], [.24, -.45, .345])
    # Yaw 90 deg: the palm (+x of the flange) faces +y, toward the operator; fingers stay up.
    np.testing.assert_allclose(right[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(left[:3, :3] @ [0, 0, 1], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(left[:3, 3], [-.085, -.455, .345])
    # Fixed axes x, y, z: roll about board x first, then yaw about board z.
    path.write_text(json.dumps({'base_xyz_m': [0, 0, 0], 'base_rpy_deg': [90, 0, 90]}))
    np.testing.assert_allclose(mount_pose('right', path)[:3, :3] @ [0, 0, 1], [1, 0, 0], atol=1e-12)
    path.write_text(json.dumps({'motor_signs': [1] * 20}))
    assert mount_pose('left', path) is None and mount_pose('left', None) is None


def test_measured_joints_come_back_as_model_qpos(mapping):
    hand = FakeHand(start_deg=12.5)
    follower = Follower('fake', mapping=mapping, connect=lambda _: hand, rate_hz=100)
    try:
        assert follower.measured_qpos() is None              # not connected yet
        follower.probe()
        wait_for(lambda: follower.measured_qpos() is not None)
        np.testing.assert_allclose(follower.measured_qpos(), np.deg2rad(12.5))
        qpos = np.zeros(20)
        qpos[mapping.order[5]] = np.deg2rad(40.)            # motor 6: index joint 2
        hand.position = mapping.ticks(qpos)
        wait_for(lambda: np.allclose(follower.measured_qpos(), qpos))
    finally:
        follower.close()
    assert follower.measured_qpos() is None


def test_hand_entering_the_view_is_followed_only_once_tracked_steadily(mapping):
    """One hand out of view holds; a hand that appears (or a side label that flips for a
    frame or two) moves the robot only after ACQUIRE seconds of steady tracking."""
    hand = FakeHand()
    follower = Follower('fake', mapping=mapping, connect=lambda _: hand, rate_hz=100, acquire_seconds=.3)
    qpos = np.zeros(20)
    qpos[mapping.order[5]] = np.deg2rad(40.)
    try:
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        follower.submit(qpos)                       # one stray frame
        time.sleep(.45)
        assert hand.holding[TARGETS + 5] == 25 and follower.snapshot()['input'] == 'acquiring'
        time.sleep(.2)                              # gone again: no input, hold
        assert follower.snapshot()['input'] == 'none' and hand.holding[TARGETS + 5] == 25
        start = time.monotonic()
        while time.monotonic() - start < .25:       # tracked steadily, but not long enough yet
            follower.submit(qpos)
            time.sleep(.02)
        assert hand.holding[TARGETS + 5] == 25
        wait_for(lambda: follower.submit(qpos) or hand.holding[TARGETS + 5] == 400)
        assert follower.snapshot()['input'] == 'live'
        # Out of view: the last target is held.
        time.sleep(.7)
        assert follower.snapshot()['input'] == 'none' and hand.holding[TARGETS + 5] == 400
    finally:
        follower.close()


def test_input_switched_to_another_hand_holds_then_eases_in(mapping):
    """Mirror mode switched: the target holds while the new hand is acquired, then the
    hand moves to it at the soft-start speed (60 deg/s), not at full speed."""
    hand = FakeHand()
    follower = Follower('fake', mapping=mapping, connect=lambda _: hand, rate_hz=100, acquire_seconds=.3)
    first, second = np.zeros(20), np.zeros(20)
    first[mapping.order[5]] = np.deg2rad(40.)
    second[mapping.order[5]] = np.deg2rad(10.)

    def feed(qpos, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            follower.submit(qpos)
            time.sleep(.02)
    try:
        follower.start()
        wait_for(lambda: follower.snapshot()['following'])
        wait_for(lambda: follower.submit(first) or hand.holding[TARGETS + 5] == 400, timeout=4.)
        feed(first, 2.2)                              # tracked all along: the soft start is over
        follower.reacquire()
        feed(second, .2)
        assert hand.holding[TARGETS + 5] == 400 and follower.snapshot()['input'] == 'acquiring'
        wait_for(lambda: follower.submit(second) or hand.holding[TARGETS + 5] < 400, timeout=1.)
        start = time.monotonic()
        wait_for(lambda: follower.submit(second) or hand.holding[TARGETS + 5] == 100, timeout=3.)
        assert time.monotonic() - start >= .35        # 30 deg: 0.5 s at 60 deg/s, 0.17 s at 180
    finally:
        follower.close()


def test_guard_never_sends_a_move_through_the_other_fingers(mapping):
    """Two collision-free poses can still have a colliding straight move between them;
    the guard stops short (or goes finger by finger) instead of sending it."""
    collision = mapping._collision()
    data = mapping.data
    rng = np.random.default_rng(3)

    def free_pose():
        while True:
            ticks = np.rint(rng.uniform(mapping.tick_lower, mapping.tick_upper)).astype(int)
            collision.pose(data, mapping._qpos(ticks))
            if collision.feasible(data):
                return ticks

    for _ in range(200):
        start, stop = free_pose(), free_pose()
        line = collision.safe_transition(data, mapping._qpos(start), mapping._qpos(stop))
        if not np.allclose(line, mapping._qpos(stop)):
            break
    else:
        pytest.fail('no blocked move found')
    ticks, short = mapping.guard(start, stop)
    assert short and not np.array_equal(ticks, stop)
    # The motors move straight from start to what is sent: that move keeps every clearance.
    begin, end = mapping._qpos(start), mapping._qpos(ticks)
    assert np.allclose(collision.safe_transition(data, begin, end), end, atol=1e-6)
    # A free move goes through unchanged.
    assert mapping.guard(start, start)[1] == []


def _follow_guarded(mapping, start, goal, cycles, step=60):
    """Speed-limited steps toward ``goal`` through the guard, as the follower sends them."""
    collision, data = mapping._collision(), mapping.data
    commanded = start
    for _ in range(cycles):
        delta = goal - commanded
        wanted = commanded + np.rint(delta * min(1., step / max(np.abs(delta).max(), 1))).astype(int)
        ticks, _ = mapping.guard(commanded, wanted)
        begin, end = mapping._qpos(commanded), mapping._qpos(ticks)
        collision.pose(data, begin)
        if collision.feasible(data):  # every move sent from a clear pose stays clear
            assert np.allclose(collision.safe_transition(data, begin, end), end, atol=1e-6)
        commanded = ticks
    return commanded


def test_guard_replans_a_blocked_move_around_the_finger_in_the_way(mapping):
    """Instead of waiting at the blocking finger, the moving finger slides along it and
    the hand gets to the target."""
    collision, data = mapping._collision(), mapping.data
    rng = np.random.default_rng(5)
    reached = tried = 0
    while tried < 6:
        start, goal = (np.rint(rng.uniform(mapping.tick_lower, mapping.tick_upper)).astype(int) for _ in range(2))
        if not all(collision.pose(data, mapping._qpos(t)) or collision.feasible(data) for t in (start, goal)):
            continue
        if np.allclose(collision.safe_transition(data, mapping._qpos(start), mapping._qpos(goal)),
                       mapping._qpos(goal), atol=1e-6):
            continue  # the straight move is free: nothing to re-plan
        tried += 1
        reached += np.abs(_follow_guarded(mapping, start, goal, 40) - goal).max() <= 5
    assert reached >= 5


def test_home_gets_out_of_a_measured_pose_lacking_clearance():
    """Logged 2026-12-16 20:01: the left little fingertip 0.2 mm from the ring finger
    (measured pose, clearance 2.2 mm). The old guard held ring and little there while
    the 초기 자세 button was pressed again and again."""
    left = JointMap.load('left', path=None)
    deg = [-48.5, 16.3, -15.5, -0.3, 0.1, 7.5, 12.7, 1.0, -3.9, 7.2, 18.8, 0.9,
           -10.4, 46.8, 50.9, 34.7, -32.6, -27.5, 20.7, 45.8]
    start = np.rint(np.asarray(deg) * 10).astype(int)
    collision = left._collision()
    collision.pose(left.data, left._qpos(start))
    assert not collision.feasible(left.data)
    home = left.ticks(np.zeros(20))
    assert np.array_equal(_follow_guarded(left, start, home, 20), home)


def test_guard_checks_the_move_the_hand_really_makes_from_where_it_is(mapping):
    """The firmware moves every joint from the measured pose to the new target. In fast moves
    the motors trail their targets by 20-30 deg (logged 2026-12-17 19:49-19:50), so a move that
    is free from the last target can cut through another finger from where the hand really is:
    the left thumb ran 3 mm into the index fingertip closing and opening a fist."""
    collision, data = mapping._collision(), mapping.data
    rng = np.random.default_rng(7)

    def free_pose():
        while True:
            ticks = np.rint(rng.uniform(mapping.tick_lower, mapping.tick_upper)).astype(int)
            collision.pose(data, mapping._qpos(ticks))
            if collision.feasible(data):
                return ticks

    def clear(start, stop):
        begin, end = mapping._qpos(start), mapping._qpos(stop)
        return np.allclose(collision.safe_transition(data, begin, end), end, atol=1e-6)

    for _ in range(300):
        commanded, stop, measured = free_pose(), free_pose(), free_pose()
        if clear(commanded, stop) and not clear(measured, stop):
            break
    else:
        pytest.fail('no move found that is free from the last target only')
    assert mapping.guard(commanded, stop)[1] == []               # the last target alone passes it
    ticks, short = mapping.guard(commanded, stop, measured=measured)
    assert short and clear(measured, ticks)                      # the real move keeps every clearance


def _tip_gap(left, ticks):
    """Thumb tip to index fingertip in the left model (m, negative inside each other)."""
    collision, data, model = left._collision(), left.data, left.model
    collision.pose(data, left._qpos(ticks))
    tips = {'link_1_4', 'link_2_4'}
    return min((mujoco.mj_geomDistance(model, data, a, b, .02, None) for a, b in collision.nearby(data, .02)
                if {model.body(model.geom_bodyid[g]).name for g in (a, b)} == tips), default=.02)


def test_fingers_pressed_together_are_never_pushed_further_in():
    """Logged 2026-12-17 19:50:20: opening a fist, the left thumb (1.4 A) and index finger stuck
    in each other, the thumb tip 3 mm inside the index tip in the model, until the controller
    dropped the connection. The guard did not check a start like that at all. Now a move that
    presses them further in only lets them slide apart; the move opening the hand goes through."""
    left = JointMap.load('left', path=None)
    measured = np.zeros(20)
    measured[:8] = [-61.8, 43.4, 1.5, -23.8, 6.3, 28.3, 78.3, 22.4]
    goal = measured.copy()
    goal[:8] = [-46.0, 29.8, -24.8, -6.9, 2.5, 0.3, 2.6, 1.3]
    start = np.rint(measured * 10).astype(int)
    assert _tip_gap(left, start) < -.0025
    press = np.rint((measured + .3 * (measured - goal)) * 10).astype(int)
    ticks, short = left.guard(start, press, measured=start)
    gaps = [_tip_gap(left, start + s * (ticks - start)) for s in np.linspace(0., 1., 11)]
    assert short and min(gaps) >= gaps[0] - 1e-4 and gaps[-1] > gaps[0]
    opened = np.rint(goal * 10).astype(int)
    assert np.array_equal(left.guard(start, opened, measured=start)[0], opened)
