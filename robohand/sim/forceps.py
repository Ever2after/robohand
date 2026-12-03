"""Measured-length tissue forceps with two spring-loaded arms."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ForcepsSpec:
    """Length from the 18 cm forceps and IMG_4631; cross sections and spring are approximate."""

    length_mm: float = 180.
    heel_mm: float = 14.
    plate_thickness_mm: float = 1.5
    rest_opening_deg: float = 3.
    maximum_opening_deg: float = 12.


def mjcf(spec: ForcepsSpec = ForcepsSpec()) -> str:
    length, heel = spec.length_mm / 1000, spec.heel_mm / 1000
    plate = spec.plate_thickness_mm / 1000
    free = length - heel
    half_angle = math.radians(spec.rest_opening_deg / 2)
    limit = math.radians(spec.maximum_opening_deg / 2)

    def arm(side):
        direction = 1 if side == "a" else -1
        y = direction * plate * .55
        geoms = []
        # Handle, narrow neck and distal jaw taper, with separate convex contacts.
        for section, start, stop, breadth in (
            ("handle", 0, .65, .007),
            ("neck", .65, .91, .004),
            ("tip", .91, 1, .0024),
        ):
            x = (start + stop) * free / 2
            radius = (stop - start) * free / 2
            geoms.append(
                f'<geom name="{section}_{side}" type="box" pos="{x:.6f} {y:.6f} 0" '
                f'size="{radius:.6f} {plate/2:.6f} {breadth/2:.6f}"/>'
            )
        return f"""
    <body name="arm_{side}" pos="{heel} 0 0">
      <joint name="open_{side}" type="hinge" axis="0 0 {direction}" range="0 {limit}"
             stiffness="0.06" springref="{half_angle}" damping="0.002"/>
      {"".join(geoms)}
      <site name="tip_{side}" pos="{free} {y} 0" size="0.0006" group="4"/>
    </body>"""

    return f"""
<mujoco model="straight_tissue_forceps">
  <compiler angle="radian"/>
  <default><geom density="7900" friction="0.6 0.004 0.0001" condim="4" rgba="0.64 0.69 0.74 1"/></default>
  <worldbody>
    <body name="forceps">
      <freejoint name="forceps"/>
      <geom name="heel" type="box" pos="{heel/2} 0 0" size="{heel/2} {plate} 0.0035"/>
      {arm("a")}
      {arm("b")}
    </body>
  </worldbody>
</mujoco>"""
