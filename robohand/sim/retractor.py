"""Double-ended skin-hook retractor (06_retraction): a thin straight rod with a short bent hook at each end.

The overall length was measured automatically in the tools_only take (VLM box -> SAM 3 mask in eight cameras ->
triangulated axis: 0.163 m, cameras 0.149-0.172 m). Rod and hook cross sections are approximate."""
from __future__ import annotations

LENGTH_M = .163
ROD_RADIUS_M = .0022
HOOK_M = .010            # each bent end, at right angles to the rod


def mjcf(length_m: float = LENGTH_M) -> str:
    rod = length_m - 2 * ROD_RADIUS_M
    return f"""
<mujoco model="retractor">
  <compiler angle="radian"/>
  <default><geom density="7900" friction="0.55 0.004 0.0001" rgba="0.70 0.72 0.75 1"/></default>
  <worldbody>
    <body name="retractor">
      <freejoint name="retractor"/>
      <geom name="rod" type="capsule" fromto="{ROD_RADIUS_M:.5f} 0 0 {length_m - ROD_RADIUS_M:.5f} 0 0" size="{ROD_RADIUS_M:.5f}"/>
      <geom name="hook_back" type="capsule" fromto="{ROD_RADIUS_M:.5f} 0 0 {ROD_RADIUS_M:.5f} 0 {-HOOK_M:.5f}" size="{ROD_RADIUS_M * .7:.5f}"/>
      <geom name="hook_tip" type="capsule" fromto="{length_m - ROD_RADIUS_M:.5f} 0 0 {length_m - ROD_RADIUS_M:.5f} 0 {-HOOK_M:.5f}" size="{ROD_RADIUS_M * .7:.5f}"/>
    </body>
  </worldbody>
</mujoco>"""
