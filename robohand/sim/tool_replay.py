"""Attach measured and interpolated instrument poses to MANO replay."""
from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from .forceps import ForcepsSpec, mjcf as forceps_mjcf
from .needle_holder import NeedleHolderSpec, mjcf as needle_holder_mjcf
from .scalpel_handle import mjcf as scalpel_mjcf
from .retractor import mjcf as retractor_mjcf
from .scissors import mjcf as scissors_mjcf
from .scene import PadSpec, workspace


@dataclass(frozen=True)
class Instrument:
    name: str
    joints: tuple[str, ...]


INSTRUMENTS = (
    Instrument("needle_holder", ("boxlock",)),
    Instrument("forceps", ("open_a", "open_b")),
    Instrument("scalpel_handle", ()),
    Instrument("retractor", ()),
    Instrument("scissors", ("boxlock",)),
)


def tool_workspace(tracks):
    """The replay scene. The pad is placed from ``tracks["pad"]``; with ``anchors`` (``recon.pad_track``) it is a
    mocap body that ``ToolAnimator`` moves, and a take without it (``absent``) shows none."""
    pad = tracks["pad"]
    base = PadSpec()
    if pad.get("absent"):
        spec = workspace()
        for geom in list(spec.body("pad").geoms):
            spec.delete(geom)
    else:
        length, width = np.asarray(pad["size_m"]) * 1000
        spec = workspace(replace(
            base, center=tuple(np.asarray(pad["center_m"]) * 1000), yaw_rad=pad["yaw_rad"],
            length=length, width=width, tray_length=length + 3, tray_width=width + 4,
            thickness=float(pad["top_m"] * 1000 - base.tray_wall),
        ))
        spec.body("pad").mocap = bool(pad.get("anchors"))
    # Keep the silicone and the metal distinguishable in the top-down preview.
    for light in spec.lights:
        light.diffuse[:] *= .6
    spec.visual.headlight.diffuse[:] = .25
    for tool in INSTRUMENTS:
        if not tracks["tools"].get(tool.name, {}).get("anchors"):
            continue
        if tool.name == "forceps":
            xml = forceps_mjcf(ForcepsSpec())
        elif tool.name == "needle_holder":
            xml = needle_holder_mjcf(NeedleHolderSpec())
        elif tool.name == "scissors":
            xml = scissors_mjcf()
        elif tool.name == "retractor":
            xml = retractor_mjcf(tracks["tools"][tool.name]["length_m"])
        else:
            xml = scalpel_mjcf(tracks["tools"][tool.name]["length_m"])
        asset = mujoco.MjSpec.from_string(xml)
        spec.worldbody.add_frame().attach_body(asset.body(tool.name), f"{tool.name}_", "")
    return spec


def blend_pose(before, after, alpha):
    a = np.asarray(before["quaternion_wxyz"])
    b = np.asarray(after["quaternion_wxyz"])
    if np.dot(a, b) < 0:
        b = -b
    q = (1 - alpha) * a + alpha * b
    q /= np.linalg.norm(q)
    # Interpolate the fitted jaw tip instead of drifting it with a rotating root.
    tip = (1 - alpha) * np.asarray(before["tip_m"]) + alpha * np.asarray(after["tip_m"])
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, q)
    offset = np.linalg.norm(np.asarray(before["tip_m"]) - before["position_m"])
    position = tip - offset * rot.reshape(3, 3)[:, 0]
    return position, q, (1 - alpha) * before["opening_deg"] + alpha * after["opening_deg"]


def sample_pose(anchors, indices, index, max_gap):
    previous = np.searchsorted(indices, index, side="right") - 1
    if previous < 0:
        return None, "hidden"
    frame = anchors[previous]
    if frame["source"] == "static_park" or index == frame["index"]:
        labels = {"static_park": "parked", "silhouette": "silhouette", "smoothed": "smoothed"}
        return (frame["position_m"], frame["quaternion_wxyz"], frame["opening_deg"]), labels.get(frame["source"], "fitted")
    if previous + 1 < len(anchors):
        next_frame = anchors[previous + 1]
        gap = next_frame["index"] - frame["index"]
        if next_frame["source"] != "static_park" and gap <= max_gap:
            return blend_pose(frame, next_frame, (index - frame["index"]) / gap), "interpolated"
    return None, "hidden"


class ToolAnimator:
    def __init__(self, model, tracks, frames):
        self.tools = []
        for spec in INSTRUMENTS:
            source = tracks["tools"].get(spec.name, {})
            anchors = source.get("anchors", [])
            if not anchors:
                continue
            indices = np.array([row["index"] for row in anchors])
            if indices[0] < 0 or indices[-1] >= frames or np.any(np.diff(indices) <= 0):
                raise ValueError(f"Invalid anchor frame indices for {spec.name}")
            prefix = f"{spec.name}_"
            joint = int(model.joint(prefix + spec.name).qposadr[0])
            opens = [int(model.joint(prefix + n).qposadr[0]) for n in spec.joints]
            # The project replays contacts kinematically, using the measured free-body positions.
            self.tools.append((spec.name, joint, opens, indices, anchors, source["max_gap_frames"]))
        self.pad = None
        if tracks["pad"].get("anchors"):
            rows = tracks["pad"]["anchors"]
            yaw = np.unwrap([row["yaw_rad"] for row in rows], period=np.pi)     # the box looks the same turned by 180
            self.pad = (int(model.body("pad").mocapid[0]), np.array([row["index"] for row in rows]),
                        np.array([row["center_m"] for row in rows]), yaw)

    def apply(self, data, index):
        state = {}
        for name, joint, opens, indices, anchors, max_gap in self.tools:
            pose, state[name] = sample_pose(anchors, indices, index, max_gap)
            position, quat, degrees = pose or ((0, 0, -2), (1, 0, 0, 0), 0)
            data.qpos[joint:joint + 7] = np.r_[position, quat]
            if opens:
                data.qpos[opens] = np.radians(degrees) / len(opens)
        if self.pad:
            mocap, indices, centers, yaw = self.pad
            angle = np.interp(index, indices, yaw)
            data.mocap_pos[mocap] = [np.interp(index, indices, centers[:, 0]), np.interp(index, indices, centers[:, 1]), 0.]
            data.mocap_quat[mocap] = [np.cos(angle / 2), 0., 0., np.sin(angle / 2)]
        return state
