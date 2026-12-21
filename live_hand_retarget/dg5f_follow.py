"""Stream retargeted Tesollo joint angles to the physical DG-5F-M hands.

One Follower drives one hand (left or right, each on its own address and
thread, so a fault on one never stops the other). The worker owns the Modbus
socket. While following, it writes the newest
retargeted pose of its side (the same qpos the TESOLLO preview renders) as the
20 motor targets a few times per second and reads joint feedback. When that
side's tracking drops out (only the other hand in view) the last target is
held; when the hand comes back it must be tracked steadily for a moment before
the robot follows it again, slowly at first. A finger that is stuck far behind its target
(contact) stops pushing, a motor or a whole hand drawing too much current
stops at once, and a lost connection is reopened automatically.
Everything is logged to DATA_ROOT/logs/live_hand_capture.log with the prefix
"DG-5F left" / "DG-5F right".
"""

from collections import deque
import json
import logging
import threading
import time

import mujoco
import numpy as np

from robohand.paths import DATA_ROOT
from robohand.sim.dg5f import load

from .dg5f_io import ANGLE, Gains, HOSTS, HandError, OperatorHand, PRODUCTS
from .collision import COLLISION_CLEARANCE_M, SelfCollision, WIDE_CLEARANCE_M
from .retarget import robot_limits


RATE_HZ = 10.            # target updates per second
DURATION_MS = 150        # firmware time to reach each new target (about 1.5 control periods)
START_DURATION_MS = 800  # gentler first move from the resting pose to the hand pose
START_SECONDS = 1.
STALE_SECONDS = .5       # stop updating targets when tracking is older than this
# A hand that appears (start, back in view, or another hand's side label flipping
# for a few frames) is followed only once it has been tracked without a gap for
# this long; then at SOFT_SPEED_DEG_S for SOFT_START_SECONDS.
ACQUIRE_SECONDS = .4
# Each target moves at most this far per second from the last one. Large, fast
# whole-hand moves drew 100-330 mA on many motors at once right before the
# controller restarted (Ethernet link lost, registers back to defaults), so this was
# 90 deg/s; but fast human motions reach 650 deg/s and the sent targets trailed the
# retargeted pose by 16-18 deg (57 deg at p90). The whole-hand current limit and the
# checked path cover what the low speed was for; 180 deg/s halves the trail.
MAX_SPEED_DEG_S = 180.
# After a start, a reconnect or an over-current pause, follow slower for a while:
# right after a start the open hand moved ~100 deg on all 20 axes at once.
SOFT_SPEED_DEG_S = 60.
SOFT_START_SECONDS = 2.
# Over-current: one motor at or above MOTOR_LIMIT_MA holds its finger 3 deg back
# from where it is (as for contact, without waiting); all motors together at or
# above TOTAL_LIMIT_MA freeze the whole hand at its measured pose for PAUSE_SECONDS,
# unless one finger draws at least DOMINANT_SHARE of it: then only that finger is
# held back and the others keep following. (19:24 run: the left thumb alone drew
# 700-940 mA against a contact; freezing the whole hand 12 times in 13 s did not
# relieve it, because every resume pushed the thumb in again.)
# The controller restarted 11 times in 7 minutes with ~1-1.4 A total just before.
MOTOR_LIMIT_MA = 300
TOTAL_LIMIT_MA = 800
PAUSE_SECONDS = 1.
DOMINANT_SHARE = .5
HOLD_SETTLE_SECONDS = .5  # time a held finger gets to back off before the whole hand stops
# With the factory PD gains (P 1.0, I 0) joints came to rest 5-20 deg short of
# their targets drawing almost no current. A stiffer P and a small, capped
# integral close that gap. Written at every start, since a restart resets them.
FOLLOW_GAINS = Gains(p=2., d=3., i=.01, i_limit=10.)
# "초기 자세": every joint to model 0 deg (fingers straight), slowly.
HOME_SPEED_DEG_S = 60.
# Every target is checked in the model before it is sent: the straight joint-space
# moves to it from the last target and from the measured pose must keep the
# retargeter's clearances (less GUARD_RELAX_M for the 0.1 deg register rounding),
# swept motion included. The retargeter checks
# its own consecutive poses, but the hand gets every 3rd or so of them, after a speed
# limit, and jumps when a hand comes back into view: those moves were never checked.
GUARD_RELAX_M = .0003
# The move from the measured pose (see JointMap.guard) keeps this much more room between
# the thumb and the other fingers: motors that trail their targets unevenly leave that
# straight line by a few millimetres. Replayed with the thumb at twice (or half) the
# other fingers' lag, nothing overlapped with it; without it the right thumb tip still
# went 2.4 mm into the index fingertip.
THUMB_MARGIN_M = .0015
MAPPING_FILE = DATA_ROOT / 'dg5f_mount.json'

# Contact handling, in 0.1 degree register ticks.
BLOCK_ERROR = 60         # 6 deg behind the commanded target ...
BLOCK_STILL = 3          # ... moving less than 0.3 deg per cycle ...
CONTACT_MA = 80          # ... while the motor actually pushes (the default P-only servo
                         # also rests 5-20 deg short with ~0-20 mA: that is not contact) ...
BLOCK_SECONDS = .4       # ... for this long counts as blocked
BACKOFF = 30             # hold the finger 3 deg back from where it got stuck
RETRY_SECONDS = 3.       # then try the retargeted pose again ...
RETRY_MAX_SECONDS = 12.  # ... waiting twice as long each time the retry is stopped again
RETRY_FORGET_SECONDS = 10.  # a hold this long after the last retry starts over at RETRY_SECONDS

RECONNECT_DELAY = .5
RECONNECT_WINDOW = 20.   # a controller restart drops the link for ~4 s, then boots
LOG_SECONDS = 2.

FINGERS = ('엄지', '검지', '중지', '약지', '소지')
FINGER_LOG = ('thumb', 'index', 'middle', 'ring', 'little')
SIDE_NAMES = {'left': '왼손', 'right': '오른손'}

log = logging.getLogger('dg5f')


class WrongHand(HandError):
    """The address answered with the other hand (cables or addresses swapped)."""


class _SideLog(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return msg.replace('DG-5F', f'DG-5F {self.extra["side"]}', 1), kwargs


def hand_config(side, path=MAPPING_FILE):
    """The settings in ``path`` for one hand: a "left" or "right" object overrides the
    top-level entries for that hand. Empty when there is no file."""
    if path is None or not path.is_file():
        return {}
    try:
        config = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as error:
        log.warning('DG-5F mapping %s ignored: %s', path, error)
        return {}
    return {**config, **config[side]} if isinstance(config.get(side), dict) else config


def mount_pose(side, path=MAPPING_FILE):
    """Board-frame pose (4x4) of the hand's mount flange, from ``base_xyz_m`` (m) and
    ``base_rpy_deg`` (rotations about the fixed board x, y, then z axes), or None when
    not set. The model's flange has the fingers along +z and the palm facing +x."""
    config = hand_config(side, path)
    try:
        position = np.asarray(config['base_xyz_m'], float)
        roll, pitch, yaw = np.deg2rad(np.asarray(config['base_rpy_deg'], float))
    except (KeyError, TypeError, ValueError):
        return None
    if position.shape != (3,) or not np.isfinite([*position, roll, pitch, yaw]).all():
        return None
    def turn(angle, a, b):
        rotation = np.eye(3)
        rotation[[a, a, b, b], [a, b, a, b]] = np.cos(angle), -np.sin(angle), np.sin(angle), np.cos(angle)
        return rotation
    pose = np.eye(4)
    pose[:3, :3] = turn(yaw, 0, 1) @ turn(pitch, 2, 0) @ turn(roll, 1, 2)
    pose[:3, 3] = position
    return pose


def joint_ids(model):
    """Joint ids in motor order (finger 1..5, joint 1..4). The left model spells them 'joing_'."""
    names = [model.joint(i).name for i in range(model.njnt)]
    ids = []
    for finger in range(1, 6):
        for joint in range(1, 5):
            name, = [n for n in names if n.endswith(f'_{finger}_{joint}')]
            ids.append(model.joint(name).id)
    return ids


class JointMap:
    """Model qpos (rad) <-> motor registers (0.1 deg, motor 1..20 = thumb..little, proximal..distal).

    motor_deg = motor_zero_deg + motor_signs * model_deg
    """

    def __init__(self, model, signs=None, zeros_deg=None, side='right'):
        robot_limits(model, side)
        self.side = side
        ids = joint_ids(model)
        self.order = model.jnt_qposadr[ids]
        if model.nq != 20 or len(set(self.order)) != 20:
            raise ValueError('DG-5F 모델의 20축 순서 오류')
        ranges = model.jnt_range[ids]
        self.lower, self.upper = ranges.T  # motor order
        self.model = model
        self.collision = None
        self.signs = np.ones(20) if signs is None else np.asarray(signs, float)
        self.zeros = np.zeros(20) if zeros_deg is None else np.asarray(zeros_deg, float)
        if self.signs.shape != (20,) or self.zeros.shape != (20,):
            raise ValueError('motor_signs / motor_zero_deg 는 20개여야 합니다')
        ends = self.zeros + self.signs * np.rad2deg(np.stack([self.lower, self.upper]))
        self.tick_lower = np.ceil(ends.min(axis=0) * 10).astype(int)
        self.tick_upper = np.floor(ends.max(axis=0) * 10).astype(int)

    @classmethod
    def load(cls, side='right', path=MAPPING_FILE):
        """A "left" or "right" object in the file overrides its top-level lists for that hand."""
        spec, _ = load(side)
        model = spec.compile()
        config = hand_config(side, path)
        return cls(model, config.get('motor_signs'), config.get('motor_zero_deg'), side)

    def ticks(self, qpos):
        angles = np.clip(np.asarray(qpos, float)[self.order], self.lower, self.upper)
        degrees = self.zeros + self.signs * np.rad2deg(angles)
        return np.clip(np.rint(degrees * 10), -1800, 1800).astype(int)

    def clip_ticks(self, ticks, allow=None):
        """Keep motor targets inside the joint limits (no backward bending). A joint
        already outside (seeded from a limp, bent-back pose) may stay where ``allow``
        has it, so it returns gradually instead of jumping."""
        lower, upper = self.tick_lower, self.tick_upper
        if allow is not None:
            lower, upper = np.minimum(lower, allow), np.maximum(upper, allow)
        return np.clip(ticks, lower, upper)

    def model_degrees(self, motor_ticks):
        """Motor register ticks -> model degrees, motor order."""
        return (np.asarray(motor_ticks) / 10. - self.zeros) * self.signs

    def _collision(self):
        if self.collision is None:
            self.collision = SelfCollision(self.model, COLLISION_CLEARANCE_M, wide=WIDE_CLEARANCE_M,
                                           relax=GUARD_RELAX_M)
            # Finger 1-5 of each geom's link (link_<finger>_<joint>), 0 for the palm and base.
            digit = [int(name[5]) if name[5:6].isdigit() and name[6:7] == '_' else 0
                     for name in (self.model.body(body).name for body in self.model.geom_bodyid)]
            thumb_to_finger = np.array([min(digit[a], digit[b]) == 1 < max(digit[a], digit[b])
                                        for a, b in zip(self.collision.first, self.collision.second)], bool)
            self.real_collision = self.collision.widened(THUMB_MARGIN_M * thumb_to_finger)
            self.data = mujoco.MjData(self.model)
            self.qlower = np.zeros(self.model.nq)
            self.qupper = np.zeros(self.model.nq)
            self.qlower[self.order], self.qupper[self.order] = self.lower, self.upper
        return self.collision

    def _qpos(self, motor_ticks):
        qpos = np.zeros(self.model.nq)
        qpos[self.order] = np.deg2rad(self.model_degrees(motor_ticks))
        return qpos

    def guard(self, start, stop, measured=None):
        """Motor targets to send instead of ``stop`` so that the move from ``start`` (the
        last target) keeps the self-collision clearances in the model. A blocked straight
        move is re-planned: the fingers in the way slide along the links that block them
        (see ``SelfCollision.slide``), the others go on, and what is sent is the furthest
        pose of that path the motors can reach in one straight move. Returns (ticks,
        fingers that stopped short).

        ``measured``: where the hand really is. The firmware moves every joint from there
        to the new target in DURATION_MS, so that straight move is checked too, with
        THUMB_MARGIN_M more room between the thumb and the fingers. In fast moves the
        motors trail their targets by 20-30 deg, and the move from the measured pose cut
        across the checked path: the thumb ran into the index finger closing and opening a
        fist. Now a finger whose real move would hit another waits for the hand to catch up.

        A start that already lacks clearance (a measured pose, a contact hold) only keeps
        those pairs from getting closer; links touching or overlapping there may slide
        along each other or come apart, never press further in. A start overlapping deeper
        than fingers press into each other (CONTACT_DEPTH_M) is not checked, so the hand
        can always get out of a pose the model does not describe."""
        goal = self._qpos(stop)
        reached = self._reach(self._collision(), self._qpos(start), goal)
        if measured is not None and not np.array_equal(measured, start):
            reached = self._reach(self.real_collision, self._qpos(measured), reached)
        if np.allclose(reached, goal, atol=1e-6):
            return stop, []
        short = [finger for finger in range(5) if not np.allclose(
            reached[self.order[4 * finger:4 * finger + 4]], goal[self.order[4 * finger:4 * finger + 4]], atol=1e-6)]
        ticks = np.clip(np.rint((self.zeros + self.signs * np.rad2deg(reached[self.order])) * 10),
                        -1800, 1800).astype(int)
        for finger in set(range(5)) - set(short):
            ticks[4 * finger:4 * finger + 4] = stop[4 * finger:4 * finger + 4]
        return ticks, short

    def _reach(self, collision, begin, end):
        """The furthest pose toward ``end`` (qpos) that one move from ``begin``, checked
        against ``collision``, gets."""
        collision.pose(self.data, begin)
        if not collision.feasible(self.data):
            collision = collision.loosened(self.data)
            if collision is None:
                return end
            lower, upper = np.minimum(self.qlower, begin), np.maximum(self.qupper, begin)
            end = begin + collision.separation(self.data, end - begin, lower - begin, upper - begin)
        return collision.reach(self.data, begin, end, self.qlower, self.qupper)

    def closest_links(self, motor_ticks, limit=.01):
        """Closest pair of hand links in the model at this motor pose, for contact logs."""
        self._collision()
        self.data.qpos[:] = self._qpos(motor_ticks)
        mujoco.mj_kinematics(self.model, self.data)
        best = (limit, None, None)
        for a, b in self.collision.nearby(self.data, limit):
            distance = mujoco.mj_geomDistance(self.model, self.data, a, b, limit, None)
            if distance < best[0]:
                best = (distance, a, b)
        distance, a, b = best
        if a is None:
            return f'model: no links within {limit * 1000:.0f} mm'
        names = [self.model.body(self.model.geom_bodyid[g]).name.removeprefix('link_') for g in (a, b)]
        names = ['palm' if name == 'root' else name for name in names]
        return f'model: {names[0]} - {names[1]} {distance * 1000:.1f} mm'


class ContactRelief:
    """Stop a finger from pushing when it is stuck well behind its target."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.still_since = np.full(20, np.inf)
        self.previous = None
        self.hold = {}  # finger -> (ticks[4], push direction[4], since, retry seconds)
        self.retried = {}  # finger -> (time of the last retry, its wait)

    def _hold(self, now, finger, ticks, direction):
        """Hold a finger; a retry that runs straight into another hold waits twice as long."""
        last, wait = self.retried.pop(finger, (-np.inf, RETRY_SECONDS / 2))
        retry = min(2 * wait, RETRY_MAX_SECONDS) if now - last < RETRY_FORGET_SECONDS else RETRY_SECONDS
        self.hold[finger] = (ticks, direction, now, retry)
        return retry

    def hand_overcurrent(self, now, goal, measured, current):
        """Whole hand over the limit: if one free finger draws most of it, hold just that
        finger 3 deg back from where it is, against the way it was pushing (toward
        ``goal``). Returns (event or None, whether the whole hand has to stop)."""
        per_finger = np.abs(current).reshape(5, 4).sum(axis=1)
        finger = int(np.argmax(per_finger))
        if per_finger[finger] < DOMINANT_SHARE * per_finger.sum():
            return None, True
        if finger in self.hold:
            # Already backing off: give the motor time to get there before stopping everything.
            return None, now - self.hold[finger][2] >= HOLD_SETTLE_SECONDS
        axes = slice(4 * finger, 4 * finger + 4)
        loaded = np.abs(current[axes]) >= max(.25 * np.abs(current[axes]).max(), CONTACT_MA)
        direction = np.sign(goal[axes] - measured[axes]) * loaded
        retry = self._hold(now, finger, measured[axes] - direction * BACKOFF, direction)
        return ('overcurrent', finger,
                f'over-current {FINGER_LOG[finger]} draws {int(per_finger[finger])} of {int(per_finger.sum())} mA '
                f'(hand limit {TOTAL_LIMIT_MA}): joints {(np.flatnonzero(loaded) + 1).tolist()} '
                f'goal {np.round(goal[axes] / 10., 1).tolist()} actual {np.round(measured[axes] / 10., 1).tolist()} deg, '
                f'current {current[axes].tolist()} mA -> hold this finger 3 deg back for {retry:.0f} s, '
                f'the others keep following'), False

    @property
    def held(self):
        return sorted(self.hold)

    def overcurrent(self, now, commanded, measured, current):
        """Hold every finger with a motor at or above MOTOR_LIMIT_MA, right away."""
        events = []
        # Only a motor still pushing toward its target (1 deg or more short) can be backed off.
        over = (np.abs(current) >= MOTOR_LIMIT_MA) & (np.abs(commanded - measured) >= 10)
        for finger in range(5):
            axes = slice(4 * finger, 4 * finger + 4)
            if finger in self.hold or not over[axes].any():
                continue
            direction = np.sign(commanded[axes] - measured[axes]) * over[axes]
            retry = self._hold(now, finger, measured[axes] - direction * BACKOFF, direction)
            events.append(('overcurrent', finger,
                           f'over-current {FINGER_LOG[finger]}: joints {(np.flatnonzero(over[axes]) + 1).tolist()} '
                           f'sent {np.round(commanded[axes] / 10., 1).tolist()} '
                           f'actual {np.round(measured[axes] / 10., 1).tolist()} deg, '
                           f'current {current[axes].tolist()} mA (limit {MOTOR_LIMIT_MA}) -> hold 3 deg back for {retry:.0f} s'))
        return events

    def update(self, now, desired, commanded, measured, current, goal=None):
        """Return the ticks to write and a list of (kind, finger, text) log events.

        desired: new retargeted targets, commanded: targets the motors are
        chasing (last write), measured: feedback ticks, goal: the retargeted pose
        before the speed limit (decides whether a held finger still pushes; defaults
        to desired). All in motor order.
        """
        events = []
        if self.previous is not None and commanded is not None:
            error = commanded - measured
            stuck = ((np.abs(error) >= BLOCK_ERROR) & (np.abs(measured - self.previous) <= BLOCK_STILL)
                     & (np.abs(current) >= CONTACT_MA))
            self.still_since = np.where(stuck, np.minimum(self.still_since, now), np.inf)
            for finger in range(5):
                axes = slice(4 * finger, 4 * finger + 4)
                blocked = now - self.still_since[axes] >= BLOCK_SECONDS
                if finger in self.hold or not blocked.any():
                    continue
                direction = np.sign(error[axes]) * blocked
                hold = measured[axes] - direction * BACKOFF
                retry = self._hold(now, finger, hold, direction)
                events.append(('contact', finger,
                               f'contact {FINGER_LOG[finger]}: joints {(np.flatnonzero(blocked) + 1).tolist()} '
                               f'sent {np.round(commanded[axes] / 10., 1).tolist()} '
                               f'actual {np.round(measured[axes] / 10., 1).tolist()} deg, '
                               f'current {current[axes].tolist()} mA -> hold 3 deg back for {retry:.0f} s'))
        self.previous = measured.copy()
        ticks = desired.copy()
        for finger, (hold, direction, since, retry) in list(self.hold.items()):
            axes = slice(4 * finger, 4 * finger + 4)
            pushing = ((desired if goal is None else goal)[axes] - hold) * direction > BACKOFF
            if not pushing.any() or now - since >= retry:
                del self.hold[finger]
                self.still_since[axes] = np.inf
                if pushing.any():
                    self.retried[finger] = (now, retry)
                events.append(('release', finger, f'release {FINGER_LOG[finger]}: '
                               + ('retry after hold' if pushing.any() else 'pose moved away from contact')))
            else:
                ticks[axes] = hold
        return ticks, events


def per_finger(values, reduce=np.max):
    return np.round(reduce(np.abs(np.asarray(values, float)).reshape(5, 4), axis=1), 1).tolist()


class Follower:
    def __init__(self, host=None, *, side='right', mapping=None, connect=OperatorHand,
                 rate_hz=RATE_HZ, duration_ms=DURATION_MS, gains=FOLLOW_GAINS,
                 acquire_seconds=ACQUIRE_SECONDS):
        self.side = side
        self.name = SIDE_NAMES[side]
        self.host = HOSTS[side] if host is None else host
        self.connect = connect
        self.log = _SideLog(log, {'side': side})
        self.mapping = mapping or JointMap.load(side)
        if self.mapping.side != side:
            raise ValueError(f'{side} follower given the {self.mapping.side} joint map')
        self.acquire_seconds = acquire_seconds
        self.rate_hz = rate_hz
        self.duration_ms = duration_ms
        self.gains = gains
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.requests = []
        self.qpos = None
        self.qpos_time = self.input_since = -np.inf
        self.total_ma = None
        self.status = '연결 전'
        self.connected = self.servo_on = self.following = False
        self.target_deg = self.sent_deg = self.feedback_deg = None
        self.held = []
        self.sent = 0
        self.closed = False
        self.thread = threading.Thread(target=self.run, name=f'dg5f-follow-{side}', daemon=True)
        self.thread.start()

    # UI side ------------------------------------------------------------

    def _request(self, name):
        with self.lock:
            if not self.closed:
                self.requests.append(name)
        self.wake.set()

    def probe(self):
        self._request('connect')

    def start(self):
        self._request('start')

    def stop(self):
        """Stop sending new targets; the servo holds the last one."""
        self._request('stop')

    def home(self):
        """Stop following and move every joint to 0 deg."""
        self._request('home')

    def servo_off(self):
        self._request('servo_off')

    def set_duration(self, milliseconds):
        with self.lock:
            self.duration_ms = int(milliseconds)
        self._request('duration')

    def set_gains(self, gains):
        with self.lock:
            self.gains = gains
        self._request('gains')

    def set_rate(self, hz):
        with self.lock:
            self.rate_hz = float(np.clip(hz, 1., 30.))

    def submit(self, qpos, timestamp=None):
        if qpos is None:
            return
        qpos = np.array(qpos, float)
        if qpos.shape != (20,) or not np.isfinite(qpos).all():
            return
        stamp = time.monotonic() if timestamp is None else timestamp
        with self.lock:
            if stamp < self.qpos_time:
                return
            if stamp - self.qpos_time > STALE_SECONDS:
                self.input_since = stamp  # the hand (re)appeared after a gap
            self.qpos = qpos
            self.qpos_time = stamp

    def reacquire(self):
        """The input now comes from another hand (mirror mode switched): forget it, so the
        hand holds its target, then eases in as for a hand that just came into view."""
        with self.lock:
            self.qpos = None
            self.qpos_time = self.input_since = -np.inf

    def _input_state(self, now):
        """'live', 'acquiring' (tracked, but not long enough yet) or 'none'. Call with the lock held."""
        if self.qpos is None or now - self.qpos_time > STALE_SECONDS:
            return 'none'
        return 'live' if self.qpos_time - self.input_since >= self.acquire_seconds else 'acquiring'

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            return dict(side=self.side, name=self.name, host=self.host,
                        status=self.status, connected=self.connected, servo_on=self.servo_on,
                        following=self.following, target=self.target_deg, sent=self.sent_deg,
                        feedback=self.feedback_deg, input_age=now - self.qpos_time,
                        input=self._input_state(now), total_ma=self.total_ma,
                        count=self.sent, held=[FINGERS[f] for f in self.held], gains=self.gains)

    def measured_qpos(self):
        """The joint angles last read from the connected hand, as model qpos (rad), or None."""
        with self.lock:
            if not self.connected or self.feedback_deg is None:
                return None
            qpos = np.zeros(len(self.mapping.order))
            qpos[self.mapping.order] = np.deg2rad(self.feedback_deg)
        return qpos

    def close(self, *, servo_off=True):
        with self.lock:
            self.requests = ['servo_off'] if servo_off else []
            self.closed = True
        self.wake.set()
        self.thread.join(timeout=3.)

    # Worker -------------------------------------------------------------

    def _set(self, **values):
        with self.lock:
            for key, value in values.items():
                setattr(self, key, value)

    def _begin(self, device, reason):
        """Position mode, seed targets with the measured pose, servo on."""
        was_running = device.running()
        device.prepare_position_control()
        self._apply_gains(device)
        state = device.feedback()
        measured = np.rint(state.position / ANGLE).astype(int)
        device.set_durations(START_DURATION_MS)
        device.targets(measured)
        device.system(True)
        self.relief.reset()
        self.commanded = measured
        self.desired = None
        now = time.monotonic()
        self.start_until = now + START_SECONDS
        self.pause_until = None
        self.soft_until = now + SOFT_START_SECONDS
        self.input_live = False
        self.log.info('DG-5F %s: servo was %s, firmware %#06x, error code %d, max temp %.1f C, start deg %s',
                 reason, 'on' if was_running else 'off', state.firmware, device.error_code(),
                 state.temperature.max(), np.round(self.mapping.model_degrees(measured), 1).tolist())
        if reason.startswith('resume') and not was_running:
            self.log.warning('DG-5F controller had restarted (servo off, registers back to defaults)')

    def _home(self, device):
        """Move to 0 deg along the same checked, speed-limited path as following."""
        self._begin(device, 'home')  # position mode, gains, servo on at the measured pose
        self.home_target = self.mapping.ticks(np.zeros(20))
        self.desired = self.home_target
        self.homing = True
        self._set(servo_on=True)
        self.log.info('DG-5F home: all joints to 0 deg at %.0f deg/s (largest move %.1f deg)', HOME_SPEED_DEG_S,
                      np.abs(self.home_target - self.commanded).max() / 10.)

    def _apply_gains(self, device):
        with self.lock:
            gains = self.gains
        device.set_gains(gains)
        actual, mode, same = device.gains()
        if actual != gains or mode != int(gains.i > 0) or not same:
            self.log.warning('DG-5F gains read back as %s (mode %d, all motors equal: %s), wanted %s',
                        actual, mode, same, gains)
        else:
            self.log.info('DG-5F gains: %s', gains)

    def _open(self):
        """Connect and make sure the address answers with this side's hand."""
        device = self.connect(self.host)
        try:
            product = device.feedback().product
            if PRODUCTS.get(product) != self.side:
                raise WrongHand(f'{self.host} 에 {self.name}이 아니라 {SIDE_NAMES[PRODUCTS[product]]}'
                                f'({product:#06x})이 연결됨 · 랜선/주소 확인')
        except BaseException:
            device.close()
            raise
        return device

    def _cycle(self, device, now):
        with self.lock:
            qpos, following, duration = self.qpos, self.following, self.duration_ms
            input_state = self._input_state(now)
        if self.start_until is not None and now >= self.start_until:
            device.set_durations(duration)
            self.start_until = None
        state = device.feedback()
        measured = np.rint(state.position / ANGLE).astype(int)
        current = np.asarray(state.current_ma)
        error = device.error_code()
        if error != self.last_error:
            if error:
                self.log.warning('DG-5F firmware error code %d (motor %s) · %s', error,
                            error - 400 if 400 < error <= 420 else '?', self._describe(measured, current, state))
                # Stop pushing: hold the measured pose until the next fresh target.
                device.targets(measured)
                self.commanded, self.desired = measured, None
            else:
                self.log.info('DG-5F firmware error cleared')
            self.last_error = error
        self.history.append((now, self.commanded, measured, current))
        fresh = following and input_state == 'live'
        if following and fresh != self.input_live:
            if fresh:
                # Back in view (or first seen): ease in from wherever the hand is now.
                self.soft_until = max(self.soft_until, now + SOFT_START_SECONDS)
                self.log.info('DG-5F input live -> following at %.0f deg/s for %.0f s',
                         SOFT_SPEED_DEG_S, SOFT_START_SECONDS)
            else:
                self.log.info('DG-5F input lost -> holding the last target')
            self.input_live = fresh
        elapsed = min(now - self.last_cycle, .3)
        self.last_cycle = now
        total = int(np.abs(current).sum())
        self._set(total_ma=total)
        if following and fresh:
            self.desired = self.mapping.ticks(qpos)
        active = following or self.homing
        hand_event, freeze = None, False
        if active and total >= TOTAL_LIMIT_MA and self.pause_until is None:
            goal = self.desired if self.desired is not None else self.commanded
            hand_event, freeze = self.relief.hand_overcurrent(
                now, measured if goal is None else goal, measured, current)
        if freeze:
            # Too much current on the whole hand: stop every motor where it is, now.
            self.log.warning('DG-5F over-current: total %d mA (limit %d) -> whole hand holds its measured pose '
                        'for %.0f s, then follows at %.0f deg/s · %s', total, TOTAL_LIMIT_MA, PAUSE_SECONDS,
                        SOFT_SPEED_DEG_S, self._describe(measured, current))
            device.targets(measured)
            self.commanded = measured
            self.relief.reset()
            self.pause_until = now + PAUSE_SECONDS
            self.soft_until = self.pause_until + SOFT_START_SECONDS
        if self.pause_until is not None and now >= self.pause_until:
            self.pause_until = None
        if active and self.pause_until is None:
            if self.homing:
                self.desired = self.home_target
            desired = self.commanded if self.desired is None else self.desired
            speed = (HOME_SPEED_DEG_S if self.homing else
                     SOFT_SPEED_DEG_S if now < self.soft_until else MAX_SPEED_DEG_S)
            # One factor for all joints: the move stays the straight line the guard checks.
            # Held fingers get their hold below, so they do not slow the others down.
            delta = desired - self.commanded
            free = np.ones(20, bool)
            for finger in self.relief.held:
                free[4 * finger:4 * finger + 4] = False
            reach = max(1., speed * 10 * elapsed)
            largest = max(np.abs(delta[free]).max(initial=0), 1)
            desired = self.commanded + np.rint(delta * min(1., reach / largest)).astype(int)
            events = ([hand_event] if hand_event else []) + self.relief.overcurrent(
                now, self.commanded, measured, current)
            ticks, more = self.relief.update(now, desired, self.commanded, measured, current, goal=self.desired)
            # Holds sit 3 deg back from the measured pose: never past a joint limit.
            ticks = self.mapping.clip_ticks(ticks, allow=self.commanded)
            ticks, short = self.mapping.guard(self.commanded, ticks, measured=measured)
            if short and short != self.path_short:
                self.log.warning('DG-5F path blocked in the model: %s go around (or wait) to keep '
                                 'clearance · %s', [FINGER_LOG[f] for f in short],
                                 self.mapping.closest_links(ticks, limit=.006))
            self.path_short = short
            for kind, finger, text in events + more:
                if kind in ('contact', 'overcurrent'):
                    text += ' · ' + self.mapping.closest_links(measured)
                self.log.warning('DG-5F %s', text)
            if not np.array_equal(ticks, self.commanded):
                device.targets(ticks)
                self.commanded = ticks
                with self.lock:
                    self.sent += 1
            if fresh:
                target = np.rad2deg(np.clip(qpos[self.mapping.order], self.mapping.lower, self.mapping.upper))
                self._set(target_deg=target)
        self._set(sent_deg=None if self.commanded is None else self.mapping.model_degrees(self.commanded),
                  feedback_deg=self.mapping.model_degrees(measured), held=self.relief.held)
        if active and now >= self.next_log:
            self.next_log = now + LOG_SECONDS
            self.log.info('DG-5F follow · %s', self._describe(measured, current, state))
        status = '추종 중' if following else ('서보 켜짐 · 자세 유지' if self.servo_on else '연결됨 · 서보 꺼짐')
        if self.homing and self.servo_on:
            status = ('초기 자세(0°) 유지' if np.array_equal(self.commanded, self.home_target)
                      else '초기 자세(0°)로 이동 중')
        if following and input_state == 'acquiring':
            status += f' · {self.name} 감지 확인 중'
        elif following and not fresh:
            status += f' · {self.name} 입력 없음, 마지막 자세 유지'
        if following and self.pause_until is not None:
            status += ' · 과전류로 잠시 멈춤'
        if self.path_short:
            status += ' · 경로 충돌 회피(우회) 중: ' + '·'.join(FINGERS[f] for f in self.path_short)
        if self.relief.held:
            status += ' · 접촉·과전류로 멈춤: ' + '·'.join(FINGERS[f] for f in self.relief.held)
        if error:
            status += f' · 펌웨어 에러 {error}'
        self._set(status=status)

    def _describe(self, measured, current, state=None):
        # gap: retargeted (simulated) pose minus the real hand, lag: last sent target minus the real hand
        gap = [] if self.desired is None else per_finger((self.desired - measured) / 10.)
        lag = [] if self.commanded is None else per_finger((self.commanded - measured) / 10.)
        text = (f'gap deg {gap} lag deg {lag} current mA {per_finger(current)} '
                f'total {int(np.abs(current).sum())} mA sent {self.sent}'
                f' held {[FINGER_LOG[f] for f in self.relief.held]}')
        if state is not None:
            text += f' temp C {per_finger(state.temperature)}'
        return text

    def _dump_history(self):
        # Only samples from just before this error: a button pressed while the hand
        # was unreachable must not replay samples from an earlier session.
        recent = [entry for entry in self.history if time.monotonic() - entry[0] < 3.]
        self.history.clear()
        for t, commanded, measured, current in recent[-5:]:
            lag = [] if commanded is None else per_finger((commanded - measured) / 10.)
            self.log.warning('DG-5F   before error t-%.2fs lag deg %s current mA %s total %d mA',
                        time.monotonic() - t, lag, per_finger(current), int(np.abs(current).sum()))

    def run(self):
        self.mapping.closest_links(np.zeros(20, int))  # build the collision pairs off the control path
        device = None
        self.relief = ContactRelief()
        self.history = deque(maxlen=30)
        self.commanded = self.desired = None
        self.start_until = self.pause_until = None
        self.homing = False
        self.home_target = None
        self.path_short = []
        self.soft_until = 0.
        self.input_live = False
        self.last_error = 0
        self.next_log = 0.
        self.last_cycle = time.monotonic()
        reconnects = 0
        lost_since = None  # when the current run of reconnect attempts began
        reconnect_at = None
        opened_at = time.monotonic()
        next_cycle = time.monotonic()
        while True:
            with self.lock:
                requests, self.requests = self.requests, []
                closed = self.closed
                period = 1. / self.rate_hz
            now = time.monotonic()
            try:
                if device is None and reconnect_at is not None and now >= reconnect_at and not closed:
                    reconnect_at = None
                    reconnects += 1
                    self.log.info('DG-5F reconnect attempt %d (%.1f s after the error)', reconnects, now - lost_since)
                    device = self._open()
                    opened_at = time.monotonic()
                    self._set(connected=True)
                    self._begin(device, f'resume after reconnect {reconnects}')
                    self._set(servo_on=True, following=True)
                for name in requests:
                    if name in ('connect', 'start', 'home') and device is None:
                        device = self._open()
                        opened_at = time.monotonic()
                        state = device.feedback()
                        running = device.running()
                        self._set(connected=True, servo_on=running,
                                  status=f'연결됨 · 펌웨어 {state.firmware:#06x} · 서보 {"켜짐" if running else "꺼짐"}')
                    if name == 'home':
                        reconnect_at = None
                        self._set(following=False)
                        self._home(device)
                    if name == 'start':
                        self.homing = False
                        reconnects, reconnect_at, lost_since = 0, None, None
                        self._begin(device, 'follow start')
                        self._set(servo_on=True, following=True, sent=0)
                    elif name == 'stop':
                        reconnect_at = None
                        self.homing = False
                        self._set(following=False)
                        self.log.info('DG-5F follow stop (servo holds)')
                    elif name == 'servo_off':
                        reconnect_at = None
                        self.homing = False
                        self._set(following=False)
                        if device is not None:
                            device.system(False)
                            self._set(servo_on=False)
                            self.log.info('DG-5F servo off')
                    elif name == 'gains' and device is not None:
                        self._apply_gains(device)
                    elif name == 'duration' and device is not None and self.start_until is None:
                        device.set_durations(self.duration_ms)
                if closed:
                    break
                if device is not None:
                    self._cycle(device, now)
                    if lost_since is not None and now - opened_at > 5.:
                        self.log.info('DG-5F connection stable again after %d reconnect(s)', reconnects)
                        reconnects, lost_since = 0, None
            except (OSError, HandError) as error:
                was_following = self.following and not isinstance(error, WrongHand)
                if lost_since is None or device is not None:
                    # A fresh failure (not just another refused attempt): show what led up to it.
                    self.log.warning('DG-5F communication error: %s: %s', type(error).__name__, error or 'timed out')
                    self._dump_history()
                else:
                    self.log.info('DG-5F reconnect failed: %s: %s', type(error).__name__, error or 'timed out')
                if device is not None:
                    device.close()
                device = None
                self.commanded = None
                self.start_until = None
                self.homing = False
                if closed:
                    break
                now = time.monotonic()
                if lost_since is None:
                    lost_since = now
                if was_following and now - lost_since < RECONNECT_WINDOW:
                    reconnect_at = now + RECONNECT_DELAY
                    self._set(connected=False, status=f'통신 오류 · 재연결 중 ({now - lost_since:.0f}/'
                                                      f'{RECONNECT_WINDOW:.0f}초) · {error or "timed out"}')
                else:
                    reconnect_at = None
                    self._set(connected=False, following=False,
                              status=f'{error}' if isinstance(error, WrongHand) else
                              f'통신 오류 · {error or "timed out"} · 연결 확인 후 추종 시작을 다시 누르세요')
                    if was_following:
                        self.log.error('DG-5F gave up after %d reconnects in %.0f s', reconnects, now - lost_since)
                    reconnects, lost_since = 0, None
            next_cycle = max(next_cycle + period, time.monotonic())
            if device is None and reconnect_at is None:
                timeout = None
            elif device is None:
                timeout = max(0., reconnect_at - time.monotonic())
            else:
                timeout = max(0., next_cycle - time.monotonic())
            self.wake.wait(timeout)
            self.wake.clear()
        if device is not None:
            device.close()
        self._set(connected=False, following=False, total_ma=None)
