"""The instruments the automatic pipeline looks for, and how each is described to the VLM and to SAM 3.

A new instrument needs an entry here and a model in ``tool_silhouettes.instrument_geometry``."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    label: str              # the label the VLM answers with
    description: str        # what the VLM is told to look for
    sam_text: str           # SAM 3 concept text that goes with the VLM's box
    length_m: float         # model length for instrument_geometry


SCENE = "a camera above a surgical skills training table (a silicone suture pad on a printed calibration board)"
IGNORE = "the board's black border, printed markers, cables, the camera stands and the suture packet"

INSTRUMENTS = {
    "needle_holder": Instrument("needle_holder", "a needle driver: two finger rings, a ratchet catch between the rings, "
                                "and SHORT, BLUNT, thick jaws (about a sixth of its length)", "needle holder", .178),
    "scissors": Instrument("scissors", "surgical scissors: two finger rings, NO ratchet, and two LONG, thin, pointed "
                           "blades (about a third of its length)", "scissors", .114),
    "forceps": Instrument("forceps", "tissue forceps / tweezers, two long thin straight arms joined at one end, no rings",
                          "tweezers", .18),
    "scalpel_handle": Instrument("scalpel", "a flat metal scalpel handle (a blade may be attached)", "scalpel", .1406),
    "retractor": Instrument("retractor", "a thin straight metal rod about 16 cm long with a small bent hook at each end "
                            "(skin-hook retractor), no rings", "metal rod", .163),
}

# Instruments tracked in each task of the dataset. Scissors are modelled but not tracked in 04: as a fourth label
# the VLM mixed up all four, and described only as a look-alike to ignore it called the held needle holder
# "scissors" often enough to cost needle-holder coverage (133107: 264 instead of 336 of 350 samples).
TASKS = {"04_incision_suturing": ("needle_holder", "forceps", "scalpel_handle"),
         "05_tray_preparation": ("forceps",),       # the 18 cm forceps transfers gauze and cotton into the tray
         "06_retraction": ("retractor", "forceps")}

# The suture pad as once placed for 04_incision_suturing (board frame), for the replay of a take whose pad was not
# tracked; ``pad_track`` writes each take's own (moving) pad.
PAD = {"center_m": [0.11970428522338414, -0.1050016779263191], "top_m": 0.009596972987588017,
       "yaw_rad": -1.031605579789739, "size_m": [0.17130760166259268, 0.09742311581683416]}


def detection_prompt(names=None):
    """The VLM prompt for the instruments ``names`` (default: all)."""
    names = list(names or INSTRUMENTS)
    lines = "\n".join(f'- "{INSTRUMENTS[n].label}": {INSTRUMENTS[n].description},' for n in names)
    return (f"This image is from {SCENE}.\nFind these surgical instruments if they are visible (held in a hand or "
            f"lying on the table):\n{lines}\nIgnore {IGNORE}.\nReturn JSON only: a list of "
            '{"label": ..., "bbox_2d": [x1, y1, x2, y2]} with coordinates normalized to 0-1000 of the image width '
            "and height. Omit instruments you cannot see.")
