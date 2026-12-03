"""Rigid visual and collision envelope of the recorded parked scalpel handle."""
from __future__ import annotations


def mjcf(length_m: float) -> str:
    # The broad grip and slim distal profile follow the photographed handle.
    return f"""
<mujoco model="scalpel_handle">
  <compiler angle="radian"/>
  <default><geom density="7900" friction="0.55 0.004 0.0001" rgba="0.67 0.70 0.73 1"/></default>
  <worldbody>
    <body name="scalpel_handle">
      <freejoint name="scalpel_handle"/>
      <geom name="grip" type="box" pos="{length_m*.36:.6f} 0 0" size="{length_m*.35:.6f} .005 .0015"/>
      <geom name="neck" type="box" pos="{length_m*.78:.6f} 0 0" size="{length_m*.08:.6f} .0035 .0012"/>
      <geom name="tip_profile" type="box" pos="{length_m*.925:.6f} 0 0" size="{length_m*.075:.6f} .002 .0008"/>
    </body>
  </worldbody>
</mujoco>"""
