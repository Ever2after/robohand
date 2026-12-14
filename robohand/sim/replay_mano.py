"""Replay reconstructed MANO meshes in the MuJoCo board frame."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
import tempfile
import time

import mujoco
import numpy as np

from .scene import BOARD, workspace

SIDES = ("left", "right")
COLORS = ((.14, .67, .83, 1.), (.99, .49, .18, 1.))


@dataclass(frozen=True)
class Trajectory:
    times: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        times, vertices, faces = self.times, self.vertices, self.faces
        if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("times must contain at least two increasing finite timestamps")
        if vertices.ndim != 4 or vertices.shape[:2] != (len(times), 2) or vertices.shape[-1] != 3:
            raise ValueError("mano_vertices must have shape (frames, 2, vertices, 3)")
        if (faces.ndim != 3 or faces.shape[0] != 2 or faces.shape[2] != 3 or not faces.shape[1]
                or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= vertices.shape[2]):
            raise ValueError("mano_faces must contain a triangle index array for each hand")
        if not self.present.any():
            raise ValueError("The trajectory contains no complete MANO meshes")

    @classmethod
    def load(cls, path: Path) -> Trajectory:
        with np.load(path, allow_pickle=False) as clip:
            return cls(clip["times"], clip["mano_vertices"], clip["mano_faces"])

    @property
    def present(self):
        return np.isfinite(self.vertices).all(axis=(2, 3))

    def frame_indices(self, fps):
        duration = self.times[-1] - self.times[0] + np.median(np.diff(self.times))
        count = max(1, int(round(duration * fps)))
        samples = self.times[0] + np.arange(count) / fps
        midpoints = (self.times[:-1] + self.times[1:]) / 2
        return np.searchsorted(midpoints, samples)


def vertex_normals(vertices, faces):
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    result = np.zeros_like(vertices)
    np.add.at(result, faces.ravel(), np.repeat(normals, 3, axis=0))
    length = np.linalg.norm(result, axis=1, keepdims=True)
    return np.divide(result, length, out=np.zeros_like(result), where=length > 0)


@dataclass(frozen=True)
class HandMesh:
    side: int
    geom: int
    mocap: int
    mesh: int
    vertex_slice: slice
    normal_slice: slice


class Replay:
    def __init__(self, trajectory: Trajectory, tools=None, *, recorded_views=(), board=None):
        self.trajectory = trajectory
        self.present = trajectory.present
        self.tool_status = {}
        self.recorded_views = recorded_views
        self.tool_smoothing = tools is not None and "tool_smoothing_sigma_frames" in tools
        if tools is not None:
            from .tool_replay import ToolAnimator, tool_workspace
            time_range = np.asarray(tools["time_s"])
            if tools["frames"] != len(trajectory.times) or not np.allclose(time_range, trajectory.times[[0, -1]], atol=1e-8, rtol=0):
                raise ValueError("The tool poses and MANO trajectory use different timelines")
            spec = tool_workspace(tools)
        else:
            spec = workspace()
        for side, name in enumerate(SIDES):
            available = np.flatnonzero(self.present[:, side])
            if not len(available):
                continue
            first = trajectory.vertices[available[0], side]
            center = first.mean(axis=0)
            local = first - center
            faces = trajectory.faces[side]
            normals = vertex_normals(local, faces)
            spec.add_mesh(name=name, uservert=local.ravel(), userface=faces.ravel(),
                          usernormal=normals.ravel(), userfacenormal=faces.ravel())
            body = spec.worldbody.add_body(name=name, mocap=True, pos=center)
            body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                          contype=0, conaffinity=0, rgba=COLORS[side])

        if recorded_views:
            from .webcam_replay import attach_board_texture

            for view in recorded_views:
                view.attach(spec)
            attach_board_texture(spec, board)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.tool_animator = ToolAnimator(self.model, tools, len(trajectory.times)) if tools is not None else None
        self.drape = None
        if tools is not None and (tools.get("props") or {}).get("drape"):
            from .tool_replay import drape_grid
            drape = tools["props"]["drape"]
            with np.load(drape["path"]) as file:
                heights, sampled = file["heights"].astype(np.float32), file["indices"]
            vertices, faces = drape_grid(drape)
            mesh = self.model.mesh("prop_drape").id
            va, na = int(self.model.mesh_vertadr[mesh]), int(self.model.mesh_normaladr[mesh])
            if self.model.mesh_vertnum[mesh] != len(vertices):
                raise RuntimeError("MuJoCo changed the vertex count of the drape")
            self.drape = (mesh, self.model.geom("prop_drape").id, slice(va, va + len(vertices)),
                          slice(na, na + int(self.model.mesh_normalnum[mesh])), vertices, faces, heights, sampled)
        self.hands = []
        for side, name in enumerate(SIDES):
            if not self.present[:, side].any():
                continue
            mesh = self.model.mesh(name).id
            va = int(self.model.mesh_vertadr[mesh])
            na = int(self.model.mesh_normaladr[mesh])
            count = trajectory.vertices.shape[2]
            if self.model.mesh_vertnum[mesh] != count or self.model.mesh_normalnum[mesh] != count:
                raise RuntimeError(f"MuJoCo changed the vertex or normal count of the {name} hand")
            self.hands.append(HandMesh(side, self.model.geom(name).id, self.model.body(name).mocapid[0],
                                       mesh, slice(va, va + count), slice(na, na + count)))

        vertices = trajectory.vertices[self.present]
        lo = np.minimum(vertices.min(axis=(0, 1)), [0, -BOARD[1], 0])
        hi = np.maximum(vertices.max(axis=(0, 1)), [BOARD[0], 0, 0])
        self.lookat = (lo + hi) / 2
        self.distance = max(0.35, 1.65 * max(hi - lo))
        self.seek(0)

    def seek(self, index):
        frame = self.trajectory.vertices[index]
        shown = [hand for hand in self.hands if self.present[index, hand.side]]
        for hand in self.hands:
            self.model.geom_rgba[hand.geom, 3] = self.present[index, hand.side]
        for hand in shown:
            self.data.mocap_pos[hand.mocap] = frame[hand.side].mean(axis=0)
        if self.tool_animator:
            self.tool_status = self.tool_animator.apply(self.data, index)
        self.data.time = self.trajectory.times[index]
        mujoco.mj_forward(self.model, self.data)
        updated = [hand.mesh for hand in shown]
        if self.drape:
            mesh, geom, vertex_slice, normal_slice, grid, faces, heights, sampled = self.drape
            k = int(np.clip(np.searchsorted(sampled, index, side="right") - 1, 0, len(sampled) - 1))
            k1 = min(k + 1, len(sampled) - 1)
            alpha = 0. if k1 == k else float(np.clip((index - sampled[k]) / (sampled[k1] - sampled[k]), 0, 1))
            a, b = heights[k].ravel(), heights[k1].ravel()
            z = np.where(np.isfinite(a) & np.isfinite(b), (1 - alpha) * a + alpha * b, np.where(np.isfinite(a), a, b))
            world = grid.copy()
            world[:, 2] = np.where(np.isfinite(z), z, -.004)       # outside the drape: under the table top
            local = (world - self.data.geom_xpos[geom]) @ self.data.geom_xmat[geom].reshape(3, 3)
            self.model.mesh_vert[vertex_slice] = local
            normals = vertex_normals(local, faces)
            if normal_slice.stop - normal_slice.start == len(normals):
                self.model.mesh_normal[normal_slice] = normals
            updated.append(mesh)
        for hand in shown:
            # Undo the compiled geom transform to preserve recorded board coordinates.
            matrix = self.data.geom_xmat[hand.geom].reshape(3, 3)
            local = (frame[hand.side] - self.data.geom_xpos[hand.geom]) @ matrix
            self.model.mesh_vert[hand.vertex_slice] = local
            self.model.mesh_normal[hand.normal_slice] = vertex_normals(local, self.trajectory.faces[hand.side])
        return updated

    def camera(self, camera: mujoco.MjvCamera, *, azimuth, elevation):
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = self.lookat
        camera.distance = self.distance
        camera.azimuth = azimuth
        camera.elevation = elevation


def interactive(replay):
    from glfw import KEY_LEFT, KEY_R, KEY_RIGHT, KEY_SPACE
    from mujoco import viewer

    keys = SimpleQueue()
    times = replay.trajectory.times - replay.trajectory.times[0]
    duration = times[-1] + np.median(np.diff(times))
    elapsed, shown, playing = 0., -1, True
    with viewer.launch_passive(replay.model, replay.data, key_callback=keys.put) as window:
        with window.lock():
            replay.camera(window.cam, azimuth=140, elevation=-37)
        previous = time.monotonic()
        while window.is_running():
            now = time.monotonic()
            if playing:
                elapsed = (elapsed + now - previous) % duration
            previous = now
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key == KEY_SPACE:
                    playing = not playing
                elif key == KEY_R:
                    elapsed = 0.
                elif key in (KEY_RIGHT, KEY_LEFT):
                    playing = False
                    current = np.searchsorted(times, elapsed, side="right") - 1
                    step = 1 if key == KEY_RIGHT else -1
                    elapsed = times[np.clip(current + step, 0, len(times) - 1)]
            index = int(np.searchsorted(times, elapsed, side="right") - 1)
            if shown != index:
                with window.lock():
                    updates = replay.seek(index)
                for mesh in updates:
                    window.update_mesh(mesh)
                shown = index
            window.sync()
            time.sleep(.01)
    # The passive viewer requests exit before its GLFW thread has closed.
    time.sleep(.25)


def render_video(replay, output: Path, fps: int, time_range=None, label=None):
    """Write an MP4. With recorded views, each column shows one webcam over its matched MuJoCo camera.
    ``time_range`` (s, on the trajectory clock) limits the frames; ``label`` names the clip in the caption."""
    from imageio_ffmpeg import write_frames
    from PIL import Image, ImageDraw, ImageFont

    clip = replay.trajectory
    frames = clip.frame_indices(fps)
    if time_range is not None:
        frames = frames[(clip.times[frames] >= time_range[0]) & (clip.times[frames] <= time_range[1])]
        if not len(frames):
            raise ValueError("No trajectory frames fall inside the requested time range")
    views = replay.recorded_views
    cameras = tuple(mujoco.MjvCamera() for _ in range(max(2, len(views))))
    if views:
        pane_w, pane_h = views[0].panel_size
        sizes = [view.render_size for view in views]
        for camera, view in zip(cameras, views):
            camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = replay.model.camera(view.camera.name).id
        titles = [f"MuJoCo  |  {view.camera.name}" for view in views]
    else:
        pane_w = pane_h = 640
        sizes = [(pane_w, pane_h)] * 2
        replay.camera(cameras[0], azimuth=90, elevation=-89.9)
        replay.camera(cameras[1], azimuth=140, elevation=-37)
        titles = ["Top view", "Oblique view"]
    draw_y = pane_h + 36 if views else 0
    width, height = len(cameras) * pane_w, draw_y + pane_h + 80
    scene = mujoco.MjvScene(replay.model, maxgeom=256)
    options = mujoco.MjvOption()
    viewports = [mujoco.MjrRect(0, 0, w, h) for w, h in sizes]
    buffers = [np.empty((h, w, 3), np.uint8) for w, h in sizes]
    font = ImageFont.load_default(size=20)
    output.parent.mkdir(parents=True, exist_ok=True)
    gl = mujoco.GLContext(max(w for w, _ in sizes), max(h for _, h in sizes))
    try:
        gl.make_current()
        context = mujoco.MjrContext(replay.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        try:
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context)
            with tempfile.TemporaryDirectory(prefix=".mano-replay-", dir=output.parent) as tmp, \
                 tempfile.TemporaryDirectory(prefix="robohand-webcams-") as cache:
                sources = ()
                if views:
                    from .webcam_replay import get_frames

                    sources = get_frames(views, clip.times[frames], Path(cache))
                movie = Path(tmp) / "replay.mp4"
                encoder = write_frames(str(movie), (width, height), fps=fps, quality=8, codec="libx264",
                                       macro_block_size=2, output_params=["-movflags", "+faststart"])
                encoder.send(None)
                try:
                    last = -1
                    for sequence, index in enumerate(frames, 1):
                        if index != last:
                            for mesh in replay.seek(index):
                                mujoco.mjr_uploadMesh(replay.model, context, mesh)
                            last = index
                        image = Image.new("RGB", (width, height), "#142133")
                        draw = ImageDraw.Draw(image)
                        if sources:
                            for column, (view, source) in enumerate(zip(views, sources)):
                                image.paste(Image.fromarray(source[sequence - 1]), (column * pane_w, 36))
                                draw.text((column * pane_w + 18, 7), f"Recorded  |  {view.camera.name}",
                                          font=font, fill="#f2f6fa")
                            if replay.tool_animator:
                                smoothing = "ON" if replay.tool_smoothing else "OFF"
                                draw.text((width - 18, 7), f"Tool smoothing {smoothing}", anchor="ra",
                                          font=font, fill="#b4cadd")
                        for column, (camera, viewport, rgb) in enumerate(zip(cameras, viewports, buffers)):
                            mujoco.mjv_updateScene(replay.model, replay.data, options, None, camera,
                                                   mujoco.mjtCatBit.mjCAT_ALL, scene)
                            mujoco.mjr_render(viewport, scene, context)
                            mujoco.mjr_readPixels(rgb, None, viewport, context)
                            frame = views[column].rendered_panel(rgb[::-1]) if views else rgb[::-1]
                            image.paste(Image.fromarray(frame), (column * pane_w, draw_y + 36))
                            draw.text((column * pane_w + 18, draw_y + 7), titles[column], font=font, fill="#f2f6fa")
                        caption_y = draw_y + pane_h + 46
                        title = f"{label}   |   " if label else ""
                        draw.text((18, caption_y),
                                  f"{title}MANO replay   |   Source {clip.times[index]:.2f} s   |   {sequence}/{len(frames)}",
                                  font=font, fill="#f2f6fa")
                        if replay.tool_status:
                            labels = {"needle_holder": "Holder", "forceps": "Forceps", "scalpel_handle": "Handle"}
                            status = "  |  ".join(f"{labels.get(name, name.replace('_', ' ').capitalize())}: {mode}"
                                                  for name, mode in replay.tool_status.items())
                            draw.text((width - 260, caption_y), status, anchor="ra", font=font, fill="#cdd9e9")
                        draw.text((width - 210, caption_y), "Left", font=font, fill="#64d8f5")
                        draw.text((width - 128, caption_y), "Right", font=font, fill="#ffa65c")
                        encoder.send(image.tobytes())
                finally:
                    encoder.close()
                if not movie.is_file() or not movie.stat().st_size:
                    raise OSError("Video encoder did not produce an MP4")
                movie.replace(output)
        finally:
            context.free()
    finally:
        gl.free()
    return len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="WiLoR + MANO result NPZ")
    parser.add_argument("--render", type=Path, metavar="MP4", help="export an MP4 with top and oblique views")
    parser.add_argument("--tools", type=Path, help="seven-view tool pose JSON")
    parser.add_argument("--fps", type=int, default=30, help="output video frames per second")
    parser.add_argument("--webcam-session", type=Path, help="recorded session with calibrated 4K webcams")
    parser.add_argument("--webcam-layout", type=Path, help="seven-view crop and camera timing manifest")
    parser.add_argument("--webcam-cameras", nargs="+", default=["rgb4k_2", "rgb4k_3"],
                        help="recorded webcams shown side by side (e.g. rgb4k_1 rgb4k_2 rgb4k_3 rgb4k_4)")
    parser.add_argument("--time-range", type=float, nargs=2, metavar=("START", "END"),
                        help="render only this interval of the trajectory clock (s)")
    parser.add_argument("--label", help="clip name shown in the caption")
    args = parser.parse_args()
    if args.time_range and not args.render:
        parser.error("--time-range applies to --render")
    if args.fps < 1:
        parser.error("--fps must be positive")
    if args.render and args.render.suffix.lower() != ".mp4":
        parser.error("--render must be an .mp4 path")
    tools = json.loads(args.tools.read_text()) if args.tools else None
    trajectory = Trajectory.load(args.trajectory)
    views, board = (), None
    if bool(args.webcam_session) != bool(args.webcam_layout) or (args.webcam_session and not args.render):
        parser.error("--webcam-session and --webcam-layout must be used together with --render")
    if args.webcam_session:
        import cv2
        from .webcam_replay import recorded_views

        cv2.setNumThreads(1)

        layout = json.loads(args.webcam_layout.read_text())
        times = np.asarray(layout["times"])
        if times.shape != trajectory.times.shape or not np.allclose(times, trajectory.times, atol=1e-8, rtol=0):
            parser.error("The webcam and trajectory timelines differ")
        views, board = recorded_views(args.webcam_session, layout, args.webcam_cameras)
    replay = Replay(trajectory, tools, recorded_views=views, board=board)
    if args.render:
        count = render_video(replay, args.render, args.fps, args.time_range, args.label)
        print(f"Rendered {count} frames at {args.fps} fps to {args.render}")
    else:
        print("Space pauses or resumes. Left/Right steps a frame. R restarts.")
        interactive(replay)


if __name__ == "__main__":
    main()
