"""Articulated model of the recorded Mayo-Hegar-style needle holder.

The pivot is the origin, +x points towards the jaws, and +z is the pin axis.
Half A has its jaw on +y and its ring on -y. Half B crosses through the gap
between A's box-lock cheeks and rotates around -z as the jaws open.
The authoring dimensions are in millimetres. MJCF and replay poses use metres.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco

STAINLESS_DENSITY = 7900.0


@dataclass(frozen=True)
class NeedleHolderSpec:
    """Plan profile from IMG_4630 and unobstructed recording views.

    The estimated pivot location preserves the recording's tool frame. Depth,
    internal clearances, pin diameter, and tooth details are modeled estimates.
    """

    length: float = 178.0
    tip_to_pivot: float = 33.0
    jaw_length: float = 21.0
    jaw_width: float = 8.8          # Combined width at the proximal shoulder.
    jaw_thickness: float = 4.0
    box_length: float = 25.0
    box_width: float = 9.6
    box_thickness: float = 5.4
    shank_diameter: float = 4.2     # Reference width for the varying shank sections.
    ring_center_from_tip: float = 162.0
    ring_offset: float = 25.7
    ring_inner_long: float = 23.5
    ring_inner_short: float = 19.6
    ring_wire: float = 4.0          # Radial width in the ring plane.
    ratchet_from_tip: float = 147.0
    ratchet_length: float = 14.0
    max_opening_deg: float = 35.0
    ratchet_engage_deg: float = 3.0
    mass_g: float | None = None
    ring_segments: int = 40
    ring_thickness: float = 3.6
    box_slot_height: float = 3.05
    tongue_thickness: float = 2.65
    pin_diameter: float = 2.45

    def __post_init__(self):
        if not 0 < self.tongue_thickness < self.box_slot_height < self.box_thickness:
            raise ValueError("The box lock needs a tongue thinner than its slot and two solid cheeks")
        if self.ring_segments < 12:
            raise ValueError("The ring needs at least 12 segments")
        if not 0 < self.pin_diameter + .4 < .72 * self.box_width:
            raise ValueError("The pin and its bore must fit inside the box lock")


def _f(*values):
    return " ".join(f"{v:.7f}" for v in values)


def _metres(*values):
    return _f(*(v * .001 for v in values))


@dataclass
class _MeshAssets:
    items: list[str] = field(default_factory=list)

    def convex(self, name, points, style):
        coordinates = _metres(*(v for point in points for v in point))
        self.items.append(f'<mesh name="{name}" vertex="{coordinates}"/>')
        return f'<geom name="{name}" type="mesh" mesh="{name}" class="{style}"/>'


def _chamfers(lo, hi, bottom, top, bevel):
    """Eight vertices around a bevelled rectangular cross-section."""
    b = min(bevel, .24 * (hi - lo), .24 * (top - bottom))
    return (
        (lo + b, bottom), (hi - b, bottom), (hi, bottom + b), (hi, top - b),
        (hi - b, top), (lo + b, top), (lo, top - b), (lo, bottom + b),
    )


def _loft(assets, name, stations, style="nh", bevel=.42):
    sections = [
        [(x, y, z) for y, z in _chamfers(lo, hi, bottom, top, bevel)]
        for x, lo, hi, bottom, top in stations
    ]
    return [
        assets.convex(name if i == 0 else f"{name}_{i}", a + b, style)
        for i, (a, b) in enumerate(zip(sections[:-1], sections[1:]))
    ]


def _annulus(assets, name, center, inner, outer, thickness, segments, style="nh", bevel=.42):
    # Keep each sector convex for both MuJoCo contact and silhouette projection.
    # Placing both radial walls on the same cuts leaves the hole open.
    radial = min(outer[0] - inner[0], outer[1] - inner[1])
    section = _chamfers(0., radial, -thickness / 2, thickness / 2, bevel)

    def cut(angle):
        c, s = math.cos(angle), math.sin(angle)
        return [
            (center[0] + (inner[0] + (outer[0] - inner[0]) * r / radial) * c,
             center[1] + (inner[1] + (outer[1] - inner[1]) * r / radial) * s, z)
            for r, z in section
        ]

    cuts = [cut(math.tau * i / segments) for i in range(segments)]
    return [assets.convex(f"{name}{i}", cuts[i] + cuts[(i + 1) % segments], style)
            for i in range(segments)]


def _box_lock(spec, assets, side, back, front):
    slot = spec.box_slot_height / 2
    outer = spec.box_thickness / 2
    half_width = spec.box_width / 2
    if side < 0:
        # The moving tongue has a bored hub. The wings are held to the slot
        # thickness until they exit the cheeks and join the jaw and shank.
        bore = spec.pin_diameter / 2 + .20
        hub = (.50 * spec.box_width, .40 * spec.box_width)
        geoms = _annulus(assets, "pivot_tongue_b", (0., 0.), (bore, bore), hub,
                         spec.tongue_thickness, 16, bevel=.13)
        half = spec.tongue_thickness / 2
        shoulder = bore + .675
        if min(front, -back, hub[0]) <= shoulder:
            raise ValueError("The box lock needs room for the bored hub and both shoulders")
        front_stations = (
            (shoulder, -.77 * half_width, .39 * half_width, -half, half),
            (shoulder + (front - shoulder) * (6 / 9.9), -.92 * half_width, -.01 * half_width, -half, half),
            (front, -.5 * spec.jaw_width, -.045, -half, half),
        )
        back_stations = (
            (back, .085, .99 * half_width, -half, half),
            (-shoulder + (back + shoulder) * (6.6 / 10.9), .01 * half_width, .90 * half_width, -half, half),
            (-shoulder, -.39 * half_width, .76 * half_width, -half, half),
        )
        return (geoms + _loft(assets, "tongue_front_b", front_stations, bevel=.19)
                + _loft(assets, "tongue_rear_b", back_stations, bevel=.19))

    # The cheeks sit above and below the tongue. Their ends converge into the
    # solid distal jaw and rear shank on their respective sides of the crossing.
    rear_height = max(slot + .10, min(outer, spec.ring_thickness / 2))
    front_height = max(slot + .10, min(outer, spec.jaw_thickness / 2))
    shape = (
        (back, -.96, -.02, rear_height),
        (.80 * back, -1.0, .25, .5 * (rear_height + outer)),
        (5.6 / 13 * back, -1.0, .78, outer),
        (1.1 / 13 * back, -1.0, .96, outer),
        (4.4 / 12 * front, -.84, .96, outer),
        (9.2 / 12 * front, -.35, .96, .5 * (front_height + outer)),
        (front, .01, spec.jaw_width / spec.box_width, front_height),
    )
    geoms = []
    for sign, name in ((1, "upper"), (-1, "lower")):
        stations = [(x, lo * half_width, hi * half_width, *sorted((sign * slot, sign * height)))
                    for x, lo, hi, height in shape]
        geoms += _loft(assets, f"box_lock_{name}", stations, bevel=.31)
    radius = spec.pin_diameter / 2
    geoms.append(f'<geom name="pivot_pin" class="nh_pin" type="cylinder" size="{_metres(radius, outer)}"/>')
    for sign, label in ((1, "top"), (-1, "bottom")):
        geoms.append(f'<geom name="pivot_pin_{label}" class="nh_pin" type="cylinder" '
                     f'pos="{_metres(0, 0, sign * (outer + .015))}" size="{_metres(radius + .35, .025)}"/>')
    return geoms


def _jaw(spec, assets, side, front):
    jaw = "a" if side > 0 else "b"
    gap = .045
    shape = ((0., 1., 1.), (.28, .96, .99), (.56, .82, .92), (.80, .64, .76),
             (.93, .48, .63), (.98, .35, .49), (1., .17, .30))
    stations = []
    for amount, width, thick in shape:
        x = front + amount * spec.jaw_length
        lo, hi = sorted((side * gap, side * spec.jaw_width * width / 2))
        z = spec.jaw_thickness * thick / 2
        stations.append((x, lo, hi, -z, z))
    geoms = _loft(assets, f"jaw_{jaw}", stations, "nh_jaw", .40)
    # Shallow visible ribs on the grasping face. Contact uses the continuous
    # jaw surface so the simulated friction does not depend on image detail.
    for i in range(11):
        fraction = .28 + .053 * i
        x = front + fraction * spec.jaw_length
        z = spec.jaw_thickness * (.40 - .22 * fraction)
        lo, hi = sorted((side * .019, side * .20))
        rib = ((x - .20, lo, hi, -z, z), (x + .13, lo, hi, -z, z))
        geoms += _loft(assets, f"jaw_rib_{jaw}{i}", rib, "nh_jaw_rib", .035)
    return geoms


def _handles(spec, assets, side, back):
    name = "a" if side > 0 else "b"
    center = (spec.tip_to_pivot - spec.ring_center_from_tip, -side * spec.ring_offset)
    inner = (spec.ring_inner_long / 2, spec.ring_inner_short / 2)
    outer = tuple(r + spec.ring_wire for r in inner)
    join_angle = math.radians(49)
    join_x = center[0] + (inner[0] + .50 * spec.ring_wire) * math.cos(join_angle)
    join_y = center[1] + side * (inner[1] + .50 * spec.ring_wire) * math.sin(join_angle)

    # Plan-view taper, with a widened and curved shoulder at the ring.
    # The profile is parameterized from the rear edge of the box to the ring.
    profile = ((0., 0., 1.08, 1.), (.14, .05, 1.17, .96), (.30, .12, 1.13, .88),
               (.52, .21, 1.06, .80), (.72, .35, 1.0, .76), (.84, .45, 1.00, .78),
               (.92, .57, 1.12, .84), (.97, .77, 1.35, .96), (1., 1., 1.34, 1.))
    start_y = -side * (.245 * spec.box_width)
    stations = []
    for longitudinal, across, width, thick in profile:
        x = back + (join_x - back) * longitudinal
        y = start_y + (join_y - start_y) * across
        radius = spec.shank_diameter * width / 2
        z = spec.ring_thickness * thick / 2
        stations.append((x, y - radius, y + radius, -z, z))
    geoms = _loft(assets, f"shank_{name}", stations, bevel=.65)
    geoms += _annulus(assets, f"ring_{name}", center, inner, outer,
                      spec.ring_thickness, spec.ring_segments, bevel=.68)

    # Opposed ratchet plates have inward facing teeth. The existing equality
    # models the lock without adding a flexible release direction to the hinge.
    rx = spec.tip_to_pivot - spec.ratchet_from_tip + side * 1.1
    lo, hi = sorted((-side * spec.ratchet_length, side * 1.3))
    z0, z1 = sorted((-side * 1.18, -side * .28))
    plate = ((rx - 2.05, lo, hi, z0, z1), (rx + 2.05, lo, hi, z0, z1))
    geoms += _loft(assets, f"ratchet_{name}", plate, bevel=.19)
    for i, x in enumerate((rx - 1.38, rx - .14, rx + 1.1)):
        z0, z1 = sorted((-side * .31, -side * .075))
        end = side * 1.04
        low, high = sorted((-side * 5.1, end))
        low_shoulder, high_shoulder = sorted((-side * 4.8, side * .74))
        tooth = ((x - .48, low, high, z0, z1), (x + .31, low_shoulder, high_shoulder, z0, z1))
        geoms += _loft(assets, f"ratchet_tooth_{name}{i}", tooth, "nh_pin", .045)
    return geoms, center


def _half(spec, assets, side):
    name = "a" if side > 0 else "b"
    front = spec.tip_to_pivot - spec.jaw_length
    back = front - spec.box_length
    handles, center = _handles(spec, assets, side, back)
    geoms = _box_lock(spec, assets, side, back, front) + _jaw(spec, assets, side, front) + handles
    geoms += [
        # Preserve the nominal reference points of tool trajectories already on disk.
        f'<site name="tip_{name}" pos="{_metres(spec.tip_to_pivot, side * 1.25, 0)}"/>',
        f'<site name="ring_{name}" pos="{_metres(*center, 0)}"/>',
    ]
    return "\n".join(geoms)


def mjcf(spec: NeedleHolderSpec = NeedleHolderSpec(), density: float | None = None) -> str:
    """Stand-alone instrument with a free root and one opening angle."""
    density = _density(spec) if density is None else density
    assets = _MeshAssets()
    a, b = _half(spec, assets, +1), _half(spec, assets, -1)
    return f"""
<mujoco model="needle_holder">
  <compiler angle="radian"/>
  <asset>
    <material name="nh_steel" rgba=".73 .75 .78 1" specular=".88" shininess=".64"/>
    <material name="nh_grip_face" rgba=".58 .62 .66 1" specular=".65" shininess=".46"/>
    <material name="nh_pin_steel" rgba=".57 .60 .64 1" specular=".80" shininess=".68"/>
    {"".join(assets.items)}
  </asset>
  <default>
    <default class="nh">
      <geom material="nh_steel" density="{density:.1f}" friction="0.5 0.005 0.0001" condim="4"/>
      <site size=".0008" group="4" rgba="1 .2 .2 1"/>
      <default class="nh_jaw">
        <geom friction="1.0 0.01 0.0001"/>
      </default>
      <default class="nh_jaw_rib">
        <geom material="nh_grip_face" contype="0" conaffinity="0" mass="0"/>
      </default>
      <default class="nh_pin">
        <geom material="nh_pin_steel"/>
      </default>
    </default>
  </default>
  <worldbody>
    <body name="needle_holder" childclass="nh">
      <freejoint name="needle_holder"/>
      {a}
      <site name="pivot" pos="0 0 0"/>
      <site name="jaw_mid" pos="{_metres(spec.tip_to_pivot - spec.jaw_length / 2, 0, 0)}"/>
      <body name="needle_holder_b">
        <joint name="boxlock" type="hinge" axis="0 0 -1" range="0 {math.radians(spec.max_opening_deg):.7f}"
               damping=".002" frictionloss=".003" armature="1e-5" solreflimit=".004 1"/>
        {b}
      </body>
    </body>
  </worldbody>
  <equality>
    <joint name="ratchet" joint1="boxlock" polycoef="0 0 0 0 0" active="false" solref=".005 1"/>
  </equality>
</mujoco>"""


def _density(spec: NeedleHolderSpec) -> float:
    if spec.mass_g is None:
        return STAINLESS_DENSITY
    probe = mujoco.MjModel.from_xml_string(mjcf(spec, density=1000.0))
    volume = probe.body_mass[1:].sum() / 1000.0
    return spec.mass_g * 1e-3 / volume


class Ratchet:
    """Holds the jaws at an angle the way the ratchet teeth do. ``prefix`` is the attach prefix."""

    def __init__(self, model: mujoco.MjModel, prefix: str = "", spec: NeedleHolderSpec = NeedleHolderSpec()):
        self.eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{prefix}ratchet")
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}boxlock")
        if self.eq < 0 or joint < 0:
            raise KeyError(f"no needle holder with prefix {prefix!r} in this model")
        self.qadr = model.jnt_qposadr[joint]
        self.engage = math.radians(spec.ratchet_engage_deg)

    def angle(self, data: mujoco.MjData) -> float:
        return float(data.qpos[self.qadr])

    def locked(self, data: mujoco.MjData) -> bool:
        return bool(data.eq_active[self.eq])

    def try_lock(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        """Engage at the current angle if the jaws are closed far enough for the teeth to meet."""
        if self.angle(data) > self.engage:
            return False
        model.eq_data[self.eq, 0] = self.angle(data)
        data.eq_active[self.eq] = 1
        return True

    def release(self, data: mujoco.MjData) -> None:
        data.eq_active[self.eq] = 0
