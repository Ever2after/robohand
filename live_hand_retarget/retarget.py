"""Hybrid hand retargeting onto the Tesollo MuJoCo model.

Every frame each DG-5F finger segment takes the palm-relative direction of the
matching human segment, so the robot bends its joints the way the person bends
theirs (in effect joint-angle mapping, solved through the robot's own
kinematics so the differently built thumb and little finger need no hand-made
formulas). When the human thumb tip comes near another fingertip, a pinch term
also pulls the two robot fingertips to the same relative offset, so pinches
close although the hands differ in proportion. Joint limits, self-collision
clearance and swept-motion checks apply to every solution.
"""

import mujoco
import numpy as np

from robohand.sim.dg5f import load

from .collision import COLLISION_CLEARANCE_M, SelfCollision, WIDE_CLEARANCE_M


FINGERS = np.arange(1, 21).reshape(5, 4)
# The two distal joints (3, 4) of every finger may bend -90..90 deg in the model,
# backward included. Checked on the meshes: positive angles curl a finger toward the
# palm on both hands, and the right thumb toward the fingers; the mirrored left thumb
# curls with negative angles. Allow flexion only.
FLEXION_ONLY = [(finger, joint) for finger in range(1, 6) for joint in (3, 4)]


def forbid_hyperextension(model, side):
    """Limit the distal joints to their flexion side of 0 deg, in place."""
    names = [model.joint(i).name for i in range(model.njnt)]  # the left model spells them 'joing_'
    for finger, joint in FLEXION_ONLY:
        name, = [n for n in names if n.endswith(f'_{finger}_{joint}')]
        limits = model.jnt_range[model.joint(name).id]
        if finger == 1 and side == 'left':
            limits[1] = min(limits[1], 0.)
        else:
            limits[0] = max(limits[0], 0.)
    return model


# Side-to-side (joint 1) limits. At 0 deg the robot fingers lie parallel, 2.1 mm apart.
# Human fingers held together converge toward their tips, so copying that direction
# drove the index and ring into the middle finger (and the middle finger 15-20 deg into
# either neighbour) on most frames, which on the real hand, a few degrees off its
# targets, meant contact. Index and ring may only spread away from the middle finger;
# the middle finger keeps within MIDDLE_SWAY_DEG of straight.
MIDDLE_SWAY_DEG = 3.
# How far index and ring may spread. The model allows 20-32 deg; a human index spreads
# about 20, a ring finger about 15. The left ring spread to its 32 deg limit with the
# little finger cupped toward it jammed both and drew 1.56 A (controller restart).
MAX_SPREAD_DEG = {2: 20., 4: 15.}


def _joint_id(model, finger, joint):
    name, = [model.joint(i).name for i in range(model.njnt) if model.joint(i).name.endswith(f'_{finger}_{joint}')]
    return model.joint(name).id


def limit_abduction(model, middle_sway_deg=MIDDLE_SWAY_DEG):
    """Index and ring spread away from the middle finger only, and at most MAX_SPREAD_DEG;
    the middle finger keeps within ``middle_sway_deg`` of straight. In place; the directions come from the model."""
    data = mujoco.MjData(model)
    tip = {finger: model.body(f'link_{finger}_4').id for finger in (2, 3, 4)}

    def gap(finger, angle):
        data.qpos[:] = 0.
        data.qpos[model.jnt_qposadr[_joint_id(model, finger, 1)]] = angle
        mujoco.mj_kinematics(model, data)
        return np.linalg.norm(data.xpos[tip[finger]] - data.xpos[tip[3]])

    for finger in (2, 4):
        limits = model.jnt_range[_joint_id(model, finger, 1)]
        spread = np.deg2rad(MAX_SPREAD_DEG[finger])
        if gap(finger, np.deg2rad(5.)) < gap(finger, 0.):  # positive turns it toward the middle finger
            limits[:] = max(limits[0], -spread), min(limits[1], 0.)
        else:
            limits[:] = max(limits[0], 0.), min(limits[1], spread)
    sway = np.deg2rad(middle_sway_deg)
    limits = model.jnt_range[_joint_id(model, 3, 1)]
    limits[:] = np.clip(limits, -sway, sway)
    return model


def robot_limits(model, side):
    """Every joint limit the retargeter and the physical hand use, in place."""
    return limit_abduction(forbid_hyperextension(model, side))


# Human landmark pairs (MediaPipe numbering) whose direction each robot segment
# follows. Robot segments run joint 2 -> joint 3 -> joint 4 -> fingertip.
HUMAN_SEGMENTS = (
    ((1, 2), (2, 3), (3, 4)),          # thumb: metacarpal, proximal, distal
    ((5, 6), (6, 7), (7, 8)),          # index: proximal, middle, distal phalanx
    ((9, 10), (10, 11), (11, 12)),     # middle
    ((13, 14), (14, 15), (15, 16)),    # ring
    # The DG-5F little finger starts with a short knuckle link (joints 2 -> 3,
    # side swing and cupping); joint 3 is its knuckle, joint 4 bends the rest.
    ((17, 18), (17, 18), (18, 20)),
)
SEGMENT_WEIGHTS = np.array([[1., 1., 1.]] * 4 + [[0., 1., 1.]])
# A direction error weighs like the end of a segment this long moving (m), which
# keeps the residuals on the scale of the solver's damping.
SEGMENT_SCALE = .04
# Pinch: thumb tip to fingertip distance in human palm lengths (wrist to middle
# knuckle). Fully on below PINCH_FULL, off above PINCH_START.
PINCH_FULL, PINCH_START = .25, .55
PINCH_WEIGHT = 3.


class Goal:
    """What the solver matches: segment directions and pinches."""

    def __init__(self, directions, weights=SEGMENT_WEIGHTS, pinches=()):
        self.directions = directions  # (5, 3, 3) unit vectors per finger segment
        self.weights = weights        # (5, 3) per segment
        self.pinches = list(pinches)  # (finger, thumb tip - fingertip target (3,), weight)


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Degenerate hand landmark geometry")
    return vector / length


def palm_basis(wrist, index, middle, pinky):
    forward = unit(middle - wrist)
    lateral = unit(np.cross(np.cross(forward, index - pinky), forward))
    return np.column_stack((lateral, np.cross(forward, lateral), forward))


# Mirror mode: each robot hand follows the mirror image of the opposite human hand.
# The goal uses only directions in the hand's own palm frame, so the reflection plane
# does not matter: the mirror image of a left hand is a right hand bent the same way,
# and the left and right DG-5F models are mirror images of each other.
MIRROR_SIDE = {'left': 'right', 'right': 'left'}


def mirror_points(points):
    """The hand reflected through the x = 0 plane of its own coordinates."""
    return np.asarray(points) * (-1., 1., 1.)


class Retargeter:
    def __init__(self, side, *, clearance=COLLISION_CLEARANCE_M, wide=WIDE_CLEARANCE_M, limits=robot_limits):
        spec, root = load(side)
        self.model = limits(spec.compile(), side)
        self.data = mujoco.MjData(self.model)
        self.root = self.model.body(root).id
        tip_meshes = [self.model.mesh(f"link_{i}_tip").id for i in range(1, 6)]
        self.tips = [int(np.flatnonzero(self.model.geom_dataid == mesh)[0]) for mesh in tip_meshes]
        self.bases = [self.model.body(f"link_{i}_1").id for i in range(1, 6)]
        self.lower, self.upper = self.model.jnt_range.T
        self.neutral = np.clip(self.model.qpos0, self.lower, self.upper)
        self.data.qpos[:] = self.neutral
        mujoco.mj_forward(self.model, self.data)
        self.anchors = self.data.xpos[self.bases].copy()
        self.lengths = np.linalg.norm(self.data.geom_xpos[self.tips] - self.anchors, axis=1)
        self.basis = palm_basis(self.data.xpos[self.root], *self.anchors[[1, 2, 4]])
        names = [self.model.joint(i).name for i in range(self.model.njnt)]  # left: 'joing_'
        self.segment_joints = [[self.model.joint(next(n for n in names if n.endswith(f'_{finger}_{joint}'))).id
                                for joint in (2, 3, 4)] for finger in range(1, 6)]
        self.point_jacobian = np.empty((3, self.model.nv))
        self.damping = .0002 * np.eye(self.model.nv)
        self.collision = SelfCollision(self.model, clearance, wide=wide) if clearance is not None else None
        if self.collision is not None and not self.collision.feasible(self.data):
            raise ValueError('Tesollo neutral pose does not meet the requested self-collision clearance')
        self.safe_qpos = self.neutral.copy()

    def goal(self, points):
        """Segment directions and active pinches of a tracked hand, in robot coordinates."""
        wrist, index, middle, pinky = points[[0, 5, 9, 17]]
        rotate = self.basis @ palm_basis(wrist, index, middle, pinky).T  # human -> robot palm
        directions = np.array([[rotate @ unit(points[b] - points[a]) for a, b in finger]
                               for finger in HUMAN_SEGMENTS])
        fingers = points[FINGERS]
        lengths = np.linalg.norm(np.diff(fingers, axis=1), axis=2).sum(axis=1)
        scale = self.lengths / np.maximum(lengths, 1e-8)
        palm = np.linalg.norm(middle - wrist)
        pinches = []
        for finger in range(1, 5):
            gap = points[4] - fingers[finger, -1]
            level = np.clip((PINCH_START - np.linalg.norm(gap) / palm) / (PINCH_START - PINCH_FULL), 0., 1.)
            if level > 0:
                level = level * level * (3. - 2. * level)  # smooth onset
                pinches.append((finger, rotate @ gap * .5 * (scale[0] + scale[finger]), PINCH_WEIGHT * level))
        return Goal(directions=directions, weights=SEGMENT_WEIGHTS, pinches=pinches)

    def update(self, points):
        return self.solve(self.goal(points))

    def segment_points(self, finger):
        data = self.data
        return [*data.xanchor[self.segment_joints[finger]], data.geom_xpos[self.tips[finger]]]

    def point_jac(self, point, body):
        mujoco.mj_jac(self.model, self.data, self.point_jacobian, None, point, body)
        return self.point_jacobian.copy()

    def residual(self, goal, jacobian=False, finger=None):
        """Goal minus the current pose, stacked, and its Jacobian (needs mj_comPos).

        With ``finger`` only that finger's terms (and pinches it takes part in)."""
        data, parts, rows = self.data, [], []
        for f in range(5) if finger is None else [finger]:
            points = self.segment_points(f)
            bodies = [self.model.jnt_bodyid[j] for j in self.segment_joints[f]] + [self.model.geom_bodyid[self.tips[f]]]
            for s in range(3):
                weight = SEGMENT_SCALE * goal.weights[f, s]
                if weight == 0:
                    continue
                vector = points[s + 1] - points[s]
                length = np.linalg.norm(vector)
                direction = vector / length
                parts.append(weight * (goal.directions[f, s] - direction))
                if jacobian:
                    moving = self.point_jac(points[s + 1], bodies[s + 1]) - self.point_jac(points[s], bodies[s])
                    rows.append(weight / length * (np.eye(3) - np.outer(direction, direction)) @ moving)
        for f, target, weight in goal.pinches:
            if finger is not None and finger not in (0, f):
                continue
            thumb, tip = self.tips[0], self.tips[f]
            parts.append(weight * (target - (data.geom_xpos[thumb] - data.geom_xpos[tip])))
            if jacobian:
                rows.append(weight * (self.point_jac(data.geom_xpos[thumb], self.model.geom_bodyid[thumb])
                                      - self.point_jac(data.geom_xpos[tip], self.model.geom_bodyid[tip])))
        residual = np.concatenate(parts) if parts else np.zeros(0)
        if not jacobian:
            return residual
        return residual, (np.vstack(rows) if rows else np.zeros((0, self.model.nv)))

    def cost(self, goal, finger=None):
        return np.linalg.norm(self.residual(goal, finger=finger))

    def error(self, goal):
        """RMS segment direction error (rad)."""
        angles = [np.arccos(np.clip(goal.directions[f, s] @ unit(points[s + 1] - points[s]), -1., 1.))
                  for f in range(5) for points in [self.segment_points(f)] for s in range(3) if goal.weights[f, s] > 0]
        return float(np.sqrt(np.mean(np.square(angles))))

    def reset(self):
        self.data.qpos[:] = self.neutral
        mujoco.mj_forward(self.model, self.data)
        self.safe_qpos = self.neutral.copy()

    def position(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)

    def safe_transition(self, start, stop):
        """Advance only through segments with enough clearance for their swept motion; a
        blocked straight line is re-planned around the links in the way (see
        ``SelfCollision.reach``). On the 2026-12-17 recording the straight line alone left
        the pose unchanged in 70-86% of frames (a fingertip resting at its clearance)."""
        return self.collision.reach(self.data, start, stop, self.lower, self.upper)

    def line_step(self, qpos, step):
        for fraction in (1., .5, .25, .125, .0625):
            self.position(qpos + fraction * step)
            if self.collision.feasible(self.data):
                return fraction
        self.position(qpos)
        return 0.

    def resolve_blocked_step(self, qpos, delta, lower, upper, hessian, gradient, goal, refine):
        self.position(qpos)
        error = self.cost(goal)
        mujoco.mj_comPos(self.model, self.data)
        rows, offsets = self.collision.linear_constraints(self.data)
        projected = self.collision.project_step(delta, lower, upper, rows, offsets)
        fraction = self.line_step(qpos, projected)
        best_error = self.cost(goal)
        if best_error > error:
            self.position(qpos)
            fraction, best_error = 0., error
        refined = refine and len(rows) > 0 and error > .085 and error - best_error < .018 * error
        if refined:
            best = self.data.qpos.copy()
            optimized = self.collision.optimize_step(projected, lower, upper, rows, offsets, hessian, gradient)
            alternate = self.line_step(qpos, optimized)
            if self.cost(goal) < best_error:
                fraction = alternate
            else:
                self.position(best)
        if fraction < .5 or np.max(np.abs(self.data.qpos - qpos)) < .006:
            # A blocked finger can limit a full-hand step. Try the remaining
            # motion of each finger separately and retain only improvements.
            desired = qpos + delta
            for index in range(5):
                joints = slice(4 * index, 4 * (index + 1))
                current = self.data.qpos.copy()
                remaining = desired[joints] - current[joints]
                if np.max(np.abs(remaining)) < .004:
                    continue
                error = self.cost(goal, index)
                candidate = current.copy()
                for fraction in (1., .5, .25, .125):
                    candidate[joints] = current[joints] + fraction * remaining
                    self.position(candidate)
                    if (self.collision.feasible(self.data)
                            and self.cost(goal, index) < error):
                        break
                else:
                    self.position(current)
        return refined

    def solve(self, goal):
        """One frame: a few constrained Gauss-Newton steps toward ``goal``, smoothed and
        checked along the way. Returns error()."""
        if self.collision is not None and not self.collision.feasible(self.data):
            self.position(self.safe_qpos)
        previous = self.data.qpos.copy()
        refined = False
        for _ in range(6):
            mujoco.mj_comPos(self.model, self.data)
            residual, jac = self.residual(goal, jacobian=True)
            qpos = self.data.qpos.copy()
            regularization = .000025 * (previous - qpos) + .000005 * (self.neutral - qpos)
            gradient = jac.T @ residual + regularization
            active = ~(((qpos <= self.lower + 1e-6) & (gradient < 0)) |
                       ((qpos >= self.upper - 1e-6) & (gradient > 0)))
            if not np.any(active):
                break
            delta = np.zeros_like(qpos)
            hessian = jac.T @ jac + self.damping
            delta[active] = np.linalg.solve(hessian[np.ix_(active, active)], gradient[active])
            lower = np.maximum(self.lower - qpos, -.16)
            upper = np.minimum(self.upper - qpos, .16)
            delta = np.clip(delta, lower, upper)
            self.position(qpos + delta)
            if self.collision is not None and not self.collision.feasible(self.data):
                refined |= self.resolve_blocked_step(qpos, delta, lower, upper, hessian, gradient, goal, not refined)
            if np.max(np.abs(self.data.qpos - qpos)) < 1e-4:
                break
        smoothed = previous + .75 * (self.data.qpos - previous)
        if self.collision is not None:
            self.safe_qpos = self.safe_transition(previous, smoothed)
            smoothed = self.safe_qpos
        self.data.qpos[:] = smoothed
        mujoco.mj_forward(self.model, self.data)
        return self.error(goal)
