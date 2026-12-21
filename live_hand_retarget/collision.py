"""Tesollo self-collision distances and joint-space clearance constraints."""

from itertools import combinations

import mujoco
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize


COLLISION_CLEARANCE_M = .0015
# Graded clearance for the physical hand. The motors trail their targets by 1-3 deg
# (more in fast moves), 1-5 mm at the fingertips: with 1.5 mm everywhere, 92% of
# retargeted poses had two links within 3 mm, and 3 deg of joint error made 30% of
# them actually overlap. Pairs with room at the straight zero pose keep up to
# WIDE_CLEARANCE_M; pairs the hand is built with close together (neighbouring
# fingers sit 2.1 mm apart side by side) keep what they have there, less
# NEUTRAL_SLACK_M; thumb tip to fingertip (a pinch) keeps PINCH_CLEARANCE_M.
WIDE_CLEARANCE_M = .004
PINCH_CLEARANCE_M = .003
NEUTRAL_SLACK_M = .0006
# Fingers pressed together overlap in the model by what their pads give (0.2-3.3 mm
# logged). Deeper than this the model does not describe the hand (a joint past its range).
CONTACT_DEPTH_M = .006


def _body_name(model, geom):
    return model.body(model.geom_bodyid[geom]).name


class SelfCollision:
    def __init__(self, model, clearance=COLLISION_CLEARANCE_M, *, wide=None, relax=0.):
        """``clearance``: the least distance any two links keep. ``wide``: if given, pairs
        with more room at the zero pose keep up to this much (see WIDE_CLEARANCE_M).
        ``relax``: subtracted from every pair's clearance afterwards (a check that must
        accept poses solved with the full clearance, after rounding)."""
        if not np.isfinite(clearance) or clearance <= 0:
            raise ValueError('Self-collision clearance must be positive')
        if np.any(model.body_jntnum > 1) or np.any(model.jnt_type != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError('Swept clearance requires one hinge per moving body')
        self.model = model
        parents = model.body_parentid
        excluded = set(model.exclude_signature)
        pairs = []
        for first, second in combinations(range(model.ngeom), 2):
            a, b = sorted((int(model.geom_bodyid[first]), int(model.geom_bodyid[second])))
            if a == b or parents[b] == a or ((a << 16) | b) in excluded:
                continue
            if ((model.geom_contype[first] & model.geom_conaffinity[second])
                    or (model.geom_contype[second] & model.geom_conaffinity[first])):
                pairs.append((first, second))
        self.first, self.second = np.asarray(pairs, dtype=int).reshape(-1, 2).T
        self.pair_clearance = np.full(len(pairs), float(clearance))
        if wide is not None and wide > clearance:
            self.pair_clearance = self.graded(clearance, wide)
        self.pair_clearance = np.maximum(self.pair_clearance - relax, 1e-5)
        self.clearance = float(self.pair_clearance.max(initial=clearance))
        self.radii = model.geom_rbound[self.first] + model.geom_rbound[self.second]
        travel = self.geom_travel_bounds()
        a, b = travel[self.first], travel[self.second]
        # Rotating both geoms by a common ancestor joint preserves their distance.
        self.relative_travel = np.where((a > 0) & (b > 0), 0., a + b)
        self.segment = np.empty(6)
        self.jac_first = np.empty((3, model.nv))
        self.jac_second = np.empty_like(self.jac_first)

    def graded(self, clearance, wide):
        model = self.model
        data = mujoco.MjData(model)
        data.qpos[:] = np.clip(model.qpos0, *model.jnt_range.T)
        mujoco.mj_kinematics(model, data)
        result = np.empty(len(self.first))
        for index, (a, b) in enumerate(zip(self.first, self.second)):
            names = sorted((_body_name(model, a), _body_name(model, b)))
            pinch = names[0] == 'link_1_4' and names[1].endswith('_4')
            room = mujoco.mj_geomDistance(model, data, a, b, wide + NEUTRAL_SLACK_M, None)
            target = min(PINCH_CLEARANCE_M, wide) if pinch else wide
            result[index] = np.clip(room - NEUTRAL_SLACK_M, clearance, target)
        return result

    def geom_travel_bounds(self):
        """Bound the speed of any mesh point under each Tesollo hinge rotation."""
        model = self.model
        bounds = np.zeros((model.ngeom, model.nv))
        for geom in range(model.ngeom):
            radius = model.geom_rbound[geom] + np.linalg.norm(model.geom_pos[geom])
            body = model.geom_bodyid[geom]
            while body:
                joint = model.body_jntadr[body]
                if joint >= 0:
                    anchor = np.linalg.norm(model.jnt_pos[joint])
                    bounds[geom, model.jnt_dofadr[joint]] = radius + anchor
                    # A hinge whose anchor is offset from the body origin can
                    # translate that origin by up to twice the offset.
                    radius += 2. * anchor
                radius += np.linalg.norm(model.body_pos[body])
                body = model.body_parentid[body]
        return bounds

    def sweep_bound(self, delta):
        return .5 * (self.relative_travel @ np.abs(delta))

    def tight_pairs(self, data, limits):
        """Find pairs whose midpoint distance cannot certify the whole interval."""
        centers = data.geom_xpos[self.first] - data.geom_xpos[self.second]
        need = (limits > self.pair_clearance) & (np.einsum('ij,ij->i', centers, centers) < (self.radii + limits) ** 2)
        for i in np.flatnonzero(need):
            if mujoco.mj_geomDistance(self.model, data, self.first[i], self.second[i], limits[i], None) < limits[i]:
                yield i

    def feasible_midpoint(self, data, limits):
        """Certify an interval using midpoint distance vs. bounded relative travel."""
        return next(self.tight_pairs(data, limits), None) is None

    def pose(self, data, qpos):
        data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, data)

    def safe_transition(self, data, start, stop):
        """How far along the straight joint-space line start -> stop the hand can go with
        every pose keeping its clearance and the swept motion in between certified. Returns
        that pose (``start`` itself if even a small step is blocked). Leaves ``data`` there."""
        step = stop - start
        count = max(1, int(np.ceil(np.max(np.abs(step)) / .018)))
        nominal = 1. / count
        stride, progress = nominal, 0.
        travel = self.sweep_bound(step)
        # Strides down to ~0.01 deg: links that start a fraction of a millimetre apart
        # (a measured pose) can only be certified in tiny steps until they separate.
        smallest = min(nominal / 16, 2e-4 / max(np.max(np.abs(step)), 1e-9))
        while progress < 1. - 1e-8 and stride >= smallest:
            end = min(1., progress + stride)
            self.pose(data, start + end * step)
            feasible = self.feasible(data)
            limits = (end - progress) * travel + .0001
            if feasible and np.any(limits > self.pair_clearance):
                self.pose(data, start + .5 * (progress + end) * step)
                feasible = self.feasible_midpoint(data, limits)
            if feasible:
                progress = end
                stride = min(nominal, stride * 2.)
            else:
                stride *= .5
        result = start + progress * step
        self.pose(data, result)
        return result

    def loosened(self, data):
        """A copy for a pose that already lacks clearance (a measured pose, a contact
        hold): each pair keeps its clearance or what it has now, whichever is less, so
        nothing gets closer while the hand moves on. Pairs touching or overlapping (under
        0.15 mm: ``safe_transition`` cannot certify any move of theirs) leave the checks
        and go to ``contacts`` instead, which ``separation`` keeps from pressing further
        in, so the hand can always get out. Overlapping links are real fingers pressed
        together (2026-12-17 19:50: the left thumb tip 3 mm into the index tip in the
        model, drawing 1.4 A). Returns None if links overlap deeper than CONTACT_DEPTH_M:
        the model no longer matches the hand, so there is nothing to check against.
        ``data`` must hold the pose."""
        clearance = self.pair_clearance.copy()
        keep = np.ones(len(clearance), bool)
        for i in self.nearby_indices(data, self.clearance):
            distance = mujoco.mj_geomDistance(self.model, data, self.first[i], self.second[i], clearance[i], None)
            if distance < -CONTACT_DEPTH_M:
                return None
            if distance < clearance[i]:
                clearance[i] = distance - 2e-5
                keep[i] = distance > 1.5e-4
        copy = object.__new__(SelfCollision)
        copy.__dict__.update(self.__dict__)
        copy.contacts = self.first[~keep], self.second[~keep]
        for name in ('first', 'second', 'radii', 'relative_travel'):
            setattr(copy, name, getattr(self, name)[keep])
        copy.pair_clearance = clearance[keep]
        copy.segment, copy.jac_first, copy.jac_second = (np.empty_like(self.segment), np.empty_like(self.jac_first),
                                                          np.empty_like(self.jac_second))
        return copy

    def widened(self, extra):
        """A copy whose pairs keep ``extra`` (m, one value per pair) more clearance."""
        copy = object.__new__(SelfCollision)
        copy.__dict__.update(self.__dict__)
        copy.pair_clearance = self.pair_clearance + extra
        copy.clearance = float(copy.pair_clearance.max(initial=self.clearance))
        copy.segment, copy.jac_first, copy.jac_second = (np.empty_like(self.segment), np.empty_like(self.jac_first),
                                                          np.empty_like(self.jac_second))
        return copy

    def separation(self, data, step, lower, upper):
        """``step`` (joint space, within ``lower``..``upper``), changed as little as needed so
        that no pair in ``contacts`` (see ``loosened``) gets closer, to first order: the
        fingers can slide along each other or come apart, never press further in.
        ``data`` must hold the pose the step starts from."""
        first, second = getattr(self, 'contacts', ((), ()))
        if not len(first):
            return step
        mujoco.mj_comPos(self.model, data)  # the Jacobians need it
        rows = []
        for a, b in zip(first, second):
            distance = mujoco.mj_geomDistance(self.model, data, a, b, .01, self.segment)
            if abs(distance) < 1e-8:
                continue
            # From the first link to the second, also when they overlap (both points
            # then lie inside the other link and the distance is negative).
            near, far = self.segment.reshape(2, 3)
            normal = (far - near) / distance
            mujoco.mj_jac(self.model, data, self.jac_first, None, near, self.model.geom_bodyid[a])
            mujoco.mj_jac(self.model, data, self.jac_second, None, far, self.model.geom_bodyid[b])
            gradient = normal @ (self.jac_second - self.jac_first)
            norm = np.linalg.norm(gradient)
            if norm > 1e-6:
                rows.append(gradient / norm)
        rows = np.asarray(rows).reshape(-1, self.model.nv)
        return self.project_step(np.clip(step, lower, upper), lower, upper, rows, np.zeros(len(rows)))

    def slide(self, data, start, stop, lower, upper, steps=4):
        """Re-plan a blocked straight move: step from ``start`` toward ``stop`` with each
        step projected onto the clearance constraints of the links nearby, so a finger
        slides along the link in its way instead of stopping at it, and certify each step
        with ``safe_transition``. Steps are no longer than ``stop - start``. Returns the
        poses after each step (empty if not even the first step moves)."""
        span = max(np.abs(stop - start).max(), 1e-6)
        pose, path = start.copy(), []
        for _ in range(steps):
            step = stop - pose
            size = np.abs(step).max()
            if size < 1e-6:
                break
            step *= min(1., span / size)
            self.pose(data, pose)
            mujoco.mj_comPos(self.model, data)  # the Jacobians need it
            rows, offsets = self.linear_constraints(data)
            low, high = lower - pose, upper - pose
            step = self.project_step(np.clip(step, low, high), low, high, rows, offsets)
            reached = self.safe_transition(data, pose, pose + step)
            if np.abs(reached - pose).max() < 1e-4:
                break
            pose = reached
            path.append(pose.copy())
        return path

    def reach(self, data, start, stop, lower, upper):
        """How far toward ``stop`` one straight, checked move from ``start`` gets, with a
        blocked line re-planned: ``slide`` around the links in the way, then keep the
        furthest pose of that path the straight move from ``start`` also reaches (the
        motors, and the next pose's check, go straight). Without this a pose resting at a
        clearance (a fingertip against another) stayed frozen whenever the straight line
        to the next pose first went closer. Leaves ``data`` at the result."""
        line = self.safe_transition(data, start, stop)
        if np.allclose(line, stop, atol=1e-6):
            return line
        reached = line
        for pose in reversed(self.slide(data, start, stop, np.minimum(lower, start), np.maximum(upper, start))):
            if np.linalg.norm(pose - stop) >= np.linalg.norm(reached - stop) - 1e-6:
                break
            if np.allclose(self.safe_transition(data, start, pose), pose, atol=1e-6):
                reached = pose
                break
        self.pose(data, reached)
        return reached

    def nearby_indices(self, data, limit):
        centers = data.geom_xpos[self.first] - data.geom_xpos[self.second]
        return np.flatnonzero(np.einsum('ij,ij->i', centers, centers) < (self.radii + limit) ** 2)

    def nearby(self, data, limit):
        indices = self.nearby_indices(data, limit)
        return zip(self.first[indices], self.second[indices])

    def minimum_distance(self, data, limit=.015):
        return min((mujoco.mj_geomDistance(self.model, data, a, b, limit, None)
                    for a, b in self.nearby(data, limit)), default=limit)

    def feasible(self, data):
        return all(mujoco.mj_geomDistance(self.model, data, self.first[i], self.second[i], limit, None)
                   >= limit - 1e-7
                   for i in self.nearby_indices(data, self.clearance)
                   for limit in (self.pair_clearance[i],))

    def linear_constraints(self, data):
        gradients = []
        shifts = []
        for i in self.nearby_indices(data, self.clearance + .0045):
            a, b, clearance = self.first[i], self.second[i], self.pair_clearance[i]
            activation = clearance + .0045
            distance = mujoco.mj_geomDistance(self.model, data, a, b, activation, self.segment)
            if not 1e-8 < distance < activation:
                continue
            first, second = self.segment.reshape(2, 3)
            normal = (second - first) / distance
            mujoco.mj_jac(self.model, data, self.jac_first, None, first, self.model.geom_bodyid[a])
            mujoco.mj_jac(self.model, data, self.jac_second, None, second, self.model.geom_bodyid[b])
            jacobian = normal @ (self.jac_second - self.jac_first)
            norm = np.linalg.norm(jacobian)
            if norm > 1e-6:
                gradients.append(jacobian / norm)
                shifts.append((clearance + .0003 - distance) / norm)
        return np.asarray(gradients).reshape(-1, self.model.nv), np.asarray(shifts)

    @staticmethod
    def project_step(step, lower, upper, rows, offsets):
        for _ in range(12):
            if not len(rows):
                break
            violation = offsets - rows @ step
            index = np.argmax(violation)
            if violation[index] <= 1e-5:
                break
            step = np.clip(step + violation[index] * rows[index], lower, upper)
        return step

    @staticmethod
    def optimize_step(step, lower, upper, rows, offsets, hessian, gradient):
        """Minimize the local IK objective when the projected step stalls."""
        scale = np.max(np.diag(hessian))
        curvature, slope = hessian / scale, gradient / scale

        def objective(delta):
            quadratic = curvature @ delta
            return (.5 * quadratic - slope) @ delta, quadratic - slope

        offsets = np.minimum(offsets, 0.)
        result = minimize(objective, step, jac=True, method='SLSQP',
                          bounds=Bounds(lower, upper), constraints=LinearConstraint(rows, offsets, np.inf),
                          options={'maxiter': 18, 'ftol': 1e-7})
        if np.isfinite(result.x).all() and np.all(rows @ result.x >= offsets - 1e-5):
            return result.x
        return step
