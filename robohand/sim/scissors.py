"""Suture scissors (04_incision_suturing): the needle holder's ring-handled hinge with longer, slimmer blades.

Overall length measured automatically on take 133305 (VLM box -> SAM 3 masks -> triangulated axis: 0.114 m,
cameras 0.091-0.116 m). The other dimensions are proportional estimates."""
from __future__ import annotations

from .needle_holder import NeedleHolderSpec, mjcf as needle_holder_mjcf

SPEC = NeedleHolderSpec(
    length=114.0, tip_to_pivot=46.0, jaw_length=40.0, jaw_width=7.0, jaw_thickness=2.5,
    box_length=9.0, box_width=6.5, box_thickness=3.6, shank_diameter=3.5,
    ring_center_from_tip=100.0, ring_offset=17.0, ring_inner_long=17.0, ring_inner_short=14.0, ring_wire=3.2,
    ratchet_from_tip=90.0, ratchet_length=1.0, max_opening_deg=40.0)


def mjcf() -> str:
    return needle_holder_mjcf(SPEC).replace('"needle_holder"', '"scissors"').replace('"needle_holder_b"', '"scissors_b"')
