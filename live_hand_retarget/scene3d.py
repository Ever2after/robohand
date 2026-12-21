"""Live point clouds and the modeled workspace in the ChArUco board frame."""

from dataclasses import dataclass
import logging
import math
import tkinter as tk

import mujoco
import numpy as np
from OpenGL import GL
from OpenGL.error import GLError
from PIL import Image, ImageTk

from robohand.calibration.geometry import board_model
from robohand.motion.geometry import Camera, transform

from .pose import HAND_BGR, HAND_BONES
from .retarget import palm_basis
from .theme import MUTED, SCENE, SCENE_GL


# Camera frustums and labels on the light background.
CAMERA_COLORS = ((.05, .58, .45), (.30, .56, .08), (.10, .45, .82),
                 (.30, .34, .82), (.50, .30, .78), (.05, .52, .66))
MAX_SIZE = (1152, 1024)
HAND_RGB = {side: np.array(bgr[::-1]) / 255. for side, bgr in HAND_BGR.items()}
HAND_EDGES = np.array(HAND_BONES)
PALM_LANDMARKS = [0, 5, 9, 17]
BOX_CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
BOX_FACES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
# The live studio in the board frame (m), measured with the D435 depth on 2026-12-17.
# The board lies on a white table (top z = 0). Past its far edge (y = -0.37) a wooden
# table 1.5 cm lower carries a two-tier shelf; the robot hands stand on its top. How
# far the wooden table reaches beyond the shelf was out of view (taken from a photo).
FLOOR_Z = -.69
WHITE_TABLE = ((.045, -.068), (.57, .30), 0., (.93, .91, .86))     # centre, half size, top z, colour
WOOD_TABLE = ((-.20, -.675), (.60, .30), -.015, (.74, .58, .40))
SHELF = ((-.22, .355), (-.66, -.37), .153, .318)  # x, y, middle and top board surfaces
SHELF_BOARD_M = .018
SHELF_RGB = (.27, .22, .18)
LEG_RGB = (.28, .34, .35)
# Each hand's flange sits on a black adapter plate (2.7 cm, half sizes along the model's
# palm and side axes), as on the real shelf.
ROBOT_PLATE_HALF = (.06, .075, .0135)
ROBOT_RGB = {'base': (.13, .13, .14), 'palm': (.76, .77, .79), 'finger': (.52, .54, .57), 'tip': (.86, .87, .88)}
# One light rig for the workspace, in board coordinates (z up; the operator stands at +y facing
# the robot hands at -y): a broad key light high above the operator's left shoulder, a weak fill
# from the other side, and ambient light from the bright room above and the floor below. Surfaces
# are shaded in linear light, so faces turned away from the key soften instead of going black,
# and every shadow falls away from the key.
KEY = np.array([.30, .45, .84]) / np.linalg.norm([.30, .45, .84])
FILL = np.array([-.55, -.35, .45]) / np.linalg.norm([-.55, -.35, .45])
KEY_LIGHT, FILL_LIGHT = .70, .12
SKY_LIGHT = np.array([.42, .43, .45])       # cool, from above
GROUND_LIGHT = np.array([.13, .12, .11])    # warm bounce, from below
GAMMA = 2.2
FLOOR_RGB = (.90, .905, .91)
SHADOW_RGB = (.10, .11, .12)


@dataclass(frozen=True)
class WorkspaceMesh:
    vertices: np.ndarray
    faces: np.ndarray

    def at_pose(self, joints):
        wrist, index, middle, pinky = joints[PALM_LANDMARKS]
        basis = palm_basis(wrist, index, middle, pinky)
        vertices = self.vertices @ basis.T + wrist
        return vertices.astype(np.float32)


def depth_cloud(frame):
    """Project sampled, color-aligned D435 depth into the calibrated board frame."""
    step = max(2, round(frame.depth.shape[1] / 160))
    depth = frame.depth[::step, ::step]
    mask = np.isfinite(depth) & (depth > .05) & (depth < 2.5)
    xyz = frame.camera.rays[::step, ::step][mask] * depth[mask, None]
    points = transform(xyz, frame.camera.world_from_camera).astype(np.float32)
    colors = frame.rgb[::step, ::step][mask].astype(np.float32) * (.72 / 255) + .06
    return points, colors


def mesh_in_board(mesh, observation):
    frame = observation.frame
    if not frame.calibrated or frame.camera is None:
        return None
    camera = frame.camera
    vertices = mesh.vertices
    if mesh.views == 1:
        if not observation.anchored:
            return None
        # WiLoR's single-view vertices lack a metric translation. Use the measured
        # wrist depth and recover the lateral offset from its per-vertex projection.
        wrist = transform(observation.points[:1], camera.camera_from_world)[0]
        depth = vertices[:, 2] + wrist[2]
        visible = ((mesh.uv >= 0) & (mesh.uv < frame.rgb.shape[1::-1])).all(axis=1)
        if np.any(depth <= .05) or visible.sum() < max(3, len(vertices) // 4):
            return None
        rays = camera.unproject(mesh.uv[visible], np.ones(visible.sum()))
        rays = transform(rays, camera.camera_from_world)
        offset = np.median(rays[:, :2] * depth[visible, None] - vertices[visible, :2], axis=0)
        vertices = vertices + [*offset, wrist[2]]
    positioned = transform(vertices, camera.world_from_camera).astype(np.float32)
    return positioned if np.isfinite(positioned).all() else None


def workspace_mesh(mesh, observation):
    if not observation.anchored:
        return None
    vertices = mesh_in_board(mesh, observation)
    if vertices is None:
        return None
    try:
        wrist, index, middle, pinky = observation.points[PALM_LANDMARKS]
        basis = palm_basis(wrist, index, middle, pinky)
    except ValueError:
        return None
    # Keep the fitted fingers in the source palm frame so the last result can
    # follow the latest local wrist position and rotation between GPU responses.
    return WorkspaceMesh((vertices - wrist) @ basis, mesh.faces)


def camera_frustum(camera):
    intr = camera.intrinsics
    corners = [(0, 0), (intr['width'] - 1, 0), (intr['width'] - 1, intr['height'] - 1), (0, intr['height'] - 1)]
    length = .14
    if camera.rays is not None:
        corners = camera.unproject(corners, [length] * 4)
    else:
        x, y = np.asarray(corners).T
        corners = transform(length * np.column_stack(((x - intr['ppx']) / intr['fx'],
                                                      (y - intr['ppy']) / intr['fy'], np.ones(4))),
                            camera.world_from_camera)
    points = np.vstack((camera.world_from_camera[:3, 3], corners))
    return points, points[[0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 3, 3, 4, 4, 1]].astype(np.float32)


def draw_arrays(mode, vertices, colors=None):
    GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
    GL.glVertexPointer(3, GL.GL_FLOAT, 0, vertices)
    if colors is not None:
        GL.glEnableClientState(GL.GL_COLOR_ARRAY)
        GL.glColorPointer(colors.shape[1], GL.GL_FLOAT, 0, colors)
    GL.glDrawArrays(mode, 0, len(vertices))
    if colors is not None:
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)
    GL.glDisableClientState(GL.GL_VERTEX_ARRAY)


def irradiance(normals):
    """Light falling on faces with these unit normals, linear RGB (1 = a fully lit white)."""
    up = .5 + .5 * normals[:, 2:3]
    return (GROUND_LIGHT + (SKY_LIGHT - GROUND_LIGHT) * up
            + KEY_LIGHT * np.clip(normals @ KEY, 0., None)[:, None]
            + FILL_LIGHT * np.clip(normals @ FILL, 0., None)[:, None])


def lit(color, normals, gain=1.):
    """The sRGB ``color`` under the light rig, shaded in linear light."""
    linear = np.asarray(color, float) ** GAMMA * irradiance(normals) * np.reshape(gain, (-1, 1))
    return np.clip(linear, 0., 1.) ** (1 / GAMMA)


def shaded_triangles(vertices, faces, color):
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    # Closed meshes enclose a positive volume with outward normals; turn a mirrored one around.
    centers = triangles.mean(axis=1)
    if np.sum(normals * (centers - centers.mean(axis=0))) < 0:
        normals = -normals
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    colors = np.repeat(lit(color, normals), 3, axis=0).astype(np.float32)
    return triangles.reshape(-1, 3), colors


def cast(xy, height):
    """Where the key light throws a point ``height`` above a surface onto it."""
    return np.asarray(xy, float) - KEY[:2] / KEY[2] * height


def tabletop(center, half_size, color=WHITE_TABLE[3]):
    """Round the corners and bevel the top while keeping the modeled table footprint."""
    radius, bevel = .026, .003
    angles = np.linspace(0, np.pi / 2, 9) + np.arange(4)[:, None] * np.pi / 2
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * (half_size[:2] - radius)
    rim = corners[:, None] + directions * radius
    top = corners[:, None] + directions * (radius - bevel)
    count = rim.shape[0] * rim.shape[1]
    indices = np.arange(count)
    next_index = np.roll(indices, -1)
    low, high = center[2] - half_size[2], center[2] + half_size[2]
    rings = [(rim, low), (rim, high - bevel), (top, high)]
    vertices = np.concatenate([np.column_stack((ring.reshape(-1, 2) + center[:2], np.full(count, z)))
                               for ring, z in rings])
    # The same topology connects the vertical edge band and the chamfer to the top.
    band = np.vstack((np.column_stack((indices, next_index, indices + count)),
                      np.column_stack((next_index, next_index + count, indices + count))))
    cap = np.column_stack((np.full(count - 2, 2 * count), indices[1:-1] + 2 * count, indices[2:] + 2 * count))
    underside = cap[:, ::-1] - 2 * count
    vertices = vertices.astype(np.float32)
    surface = shaded_triangles(vertices, np.vstack((band, band + count, cap, underside)), color)
    points, colors = surface
    # The broad key light falls off gently across the matte top.
    colors *= (.97 + .08 * (points[:, :2] - center[:2]) @ KEY[:2])[:, None]
    return surface


def box(low, high, color, pose=None):
    """A box between two corners, optionally moved by a 4x4 pose."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    corners = BOX_CORNERS * (high - low) / 2. + (high + low) / 2.
    if pose is not None:
        corners = transform(corners, pose)
    return shaded_triangles(corners.astype(np.float32), BOX_FACES, color)


def table(center_xy, half_xy, top, color):
    """A 2 cm table top with four legs down to the floor, and where the legs stand."""
    center = np.array([*center_xy, top - .01])
    half_size = np.array([*half_xy, .01])
    leg_top = top - .02
    feet = center[:2] + BOX_CORNERS[:4, :2] * (half_size[:2] - [.10, .085])
    legs = [box([*foot - .024, FLOOR_Z], [*foot + .024, leg_top], LEG_RGB) for foot in feet]
    return [tabletop(center, half_size, color), *legs], feet


def shelf():
    """The open two-tier shelf the robot hands stand on: top and middle boards, sides and back.
    Light reaches its inside only through the open front, less and less toward the back."""
    (x0, x1), (y0, y1), middle, top = SHELF
    t, bottom = SHELF_BOARD_M, WOOD_TABLE[2]
    panels = [((x0, y0, top - t), (x1, y1, top)), ((x0 + t, y0 + t, middle - t), (x1 - t, y1, middle)),
              ((x0, y0, bottom), (x0 + t, y1, top - t)), ((x1 - t, y0, bottom), (x1, y1, top - t)),
              ((x0 + t, y0, bottom), (x1 - t, y0 + t, top - t))]
    parts = [box(low, high, SHELF_RGB) for low, high in panels]
    inside = np.array([x0 + t, y0 + t, bottom]) - .001, np.array([x1 - t, y1 - .002, top - t]) + .001
    for points, colors in parts:
        centers = np.repeat(points.reshape(-1, 3, 3).mean(axis=1), 3, axis=0)
        within = np.all((inside[0] < centers) & (centers < inside[1]), axis=1)
        opening = np.clip((points[:, 1] - y0) / (y1 - y0), 0., 1.)
        colors[within] *= (.45 + .45 * opening[within])[:, None]
    return parts


class RobotHand:
    """A DG-5F hand standing on its mount in the board frame. Each link's mesh becomes a GL
    display list once; posing the hand only moves the links."""

    def __init__(self, model, mount):
        self.model = model
        self.mount = np.asarray(mount, float)
        self.data = mujoco.MjData(model)
        self.geoms = [geom for geom in range(model.ngeom) if model.geom_dataid[geom] >= 0]
        self.matrices = np.zeros((len(self.geoms), 4, 4), np.float32)
        self.lists = None
        self.qpos = None
        self.plate = box(np.multiply(ROBOT_PLATE_HALF, [-1, -1, -2]), [*ROBOT_PLATE_HALF[:2], 0.],
                         ROBOT_RGB['base'], self.mount)
        self.pose(model.qpos0)

    def pose(self, qpos):
        """Move the links to ``qpos`` (rad); False when that is the pose shown already."""
        qpos = np.asarray(qpos, float)
        if self.qpos is not None and np.array_equal(qpos, self.qpos):
            return False
        self.qpos = qpos.copy()
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        local = np.zeros((len(self.geoms), 4, 4))
        local[:, :3, :3] = self.data.geom_xmat[self.geoms].reshape(-1, 3, 3)
        local[:, :3, 3] = self.data.geom_xpos[self.geoms]
        local[:, 3, 3] = 1.
        self.matrices[:] = (self.mount @ local).transpose(0, 2, 1)  # column-major for GL
        return True

    def color(self, geom):
        name = self.model.mesh(self.model.geom_dataid[geom]).name
        if name in ('link_mount', 'link_base'):
            return ROBOT_RGB['base']
        return ROBOT_RGB['palm' if name == 'link_palm' else 'tip' if name.endswith('_tip') else 'finger']

    def compile(self):
        model, self.lists = self.model, []
        for geom in self.geoms:
            mesh = model.geom_dataid[geom]
            vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            normals = model.mesh_normal[model.mesh_normaladr[mesh]:
                                        model.mesh_normaladr[mesh] + model.mesh_normalnum[mesh]]
            faces = slice(model.mesh_faceadr[mesh], model.mesh_faceadr[mesh] + model.mesh_facenum[mesh])
            points = np.ascontiguousarray(vertices[model.mesh_face[faces]].reshape(-1, 3), np.float32)
            directions = np.ascontiguousarray(normals[model.mesh_facenormal[faces]].reshape(-1, 3), np.float32)
            index = GL.glGenLists(1)
            GL.glNewList(index, GL.GL_COMPILE)
            GL.glColor3f(*self.color(geom))
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, points)
            GL.glNormalPointer(GL.GL_FLOAT, 0, directions)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(points))
            GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
            GL.glEndList()
            self.lists.append(index)

    def draw(self):
        """Draw the links (call with lighting on) in the current GL context."""
        if self.lists is None:
            self.compile()
        for index, matrix in zip(self.lists, self.matrices):
            GL.glPushMatrix()
            GL.glMultMatrixf(matrix)
            GL.glCallList(index)
            GL.glPopMatrix()


def flat_triangles(xy, index, z, colors):
    """Triangles ``index`` over the points ``xy`` at height ``z``, with per-point colors."""
    points = np.column_stack((xy[index], np.full(len(index), z))).astype(np.float32)
    return points, np.asarray(colors, np.float32)[index]


def soft_disc(center, radii, z, center_color, edge_color, bounds=None):
    angles = np.linspace(0, 2 * np.pi, 65)
    ring = np.column_stack((np.cos(angles), np.sin(angles))) * radii + center
    if bounds is not None:
        ring = np.clip(ring, *bounds)
    spokes = np.arange(1, len(ring))
    index = np.column_stack((np.zeros_like(spokes), spokes, spokes + 1)).ravel()
    return flat_triangles(np.vstack((center, ring)), index, z, [center_color, *([edge_color] * len(ring))])


def soft_rect(low, high, z, blur, rgba, bounds=None):
    """A shadow over the rectangle ``low``..``high`` (xy): ``rgba`` inside, fading to clear across
    a penumbra ``blur`` wide on its edges."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    half = np.maximum((high - low) / 2 - blur / 2, 0.)
    corners = (low + high) / 2 + np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * half
    steps = 7
    angles = (np.linspace(0, np.pi / 2, steps) + np.arange(4)[:, None] * np.pi / 2).ravel()
    inner = np.repeat(corners, steps, axis=0)
    outer = inner + blur * np.column_stack((np.cos(angles), np.sin(angles)))
    xy = np.vstack((inner, outer))
    if bounds is not None:
        xy = np.clip(xy, *bounds)
    count = len(inner)
    ring = np.arange(count)
    following = np.roll(ring, -1)
    fill = np.array([0, 1, 2, 0, 2, 3]) * steps
    band = np.column_stack((ring, ring + count, following + count, ring, following + count, following)).ravel()
    clear = (*rgba[:3], 0.)
    return flat_triangles(xy, np.concatenate((fill, band)), z, [rgba] * count + [clear] * count)


def footprint_shadows(low, high, height, z, contact, bounds=None):
    """Soft shadows on a surface below an object over ``low``..``high``, ``height`` tall: where it
    hides the sky (``contact`` = blur, alpha) and where it blocks the key light."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    offset = cast((0., 0.), height)
    blur, alpha = contact
    return [soft_rect(low, high, z, blur, (*SHADOW_RGB, alpha), bounds),
            soft_rect(np.minimum(low, low + offset), np.maximum(high, high + offset), z + .0001,
                      blur + .3 * height, (*SHADOW_RGB, .55 * alpha), bounds)]


class SceneView(tk.Canvas):
    render_scale = 1.
    background = SCENE_GL

    def __init__(self, parent, camera_labels):
        super().__init__(parent, width=1, height=1, bg=SCENE, highlightthickness=0)
        self.labels = camera_labels
        self.context = self.photo = self.draw_id = self.drag = None
        self.failed = False
        self.saved_cameras = {}
        self.cameras = {}
        self.clouds = {}
        self.frames = {}
        self.frustums = {}
        self.picture = self.create_image(0, 0, anchor='nw')
        self.bind('<Configure>', self.schedule)
        self.bind('<Map>', self.schedule)
        for button in (1, 3):
            self.bind(f'<ButtonPress-{button}>', self.start_drag)
        self.bind('<B1-Motion>', self.orbit)
        self.bind('<B3-Motion>', self.pan)
        self.bind('<MouseWheel>', lambda event: self.zoom(event.delta / 120))
        self.bind('<Button-4>', lambda _event: self.zoom(1))
        self.bind('<Button-5>', lambda _event: self.zoom(-1))
        self.grid_points = np.asarray([(x, y, 0.) for i in np.linspace(-.6, .6, 13)
                                      for x, y in ((i, -.6), (i, .6), (-.6, i), (.6, i))], np.float32)
        self.axes = np.zeros((6, 3), np.float32)
        self.axes[1::2] = np.eye(3) * .18
        self.axes_colors = np.repeat(np.array([[.86, .26, .25], [.16, .62, .32], [.16, .42, .86]], np.float32), 2, axis=0)
        self.reset()

    def set_calibration(self, calibration):
        self.saved_cameras.clear()
        for slot, entry in (calibration.get('cameras') or {}).items():
            matrix = np.asarray(entry.get('T_board_from_camera'), dtype=float)
            if slot in self.labels and matrix.shape == (4, 4) and np.isfinite(matrix).all() and entry.get('intrinsics'):
                self.saved_cameras[slot] = Camera(slot, entry['intrinsics'], matrix, None)
        self.frames.clear()
        self.clouds.clear()
        self.frustums.clear()
        self.cameras.clear()
        self.update_frames({})
        self.reset()

    def update_frames(self, frames):
        changed = False
        for slot in self.labels:
            frame = frames.get(slot)
            camera = self.saved_cameras.get(slot) if frame is None else frame.camera if frame.calibrated else None
            if camera is not self.cameras.get(slot):
                if camera is None:
                    self.frustums.pop(slot, None)
                else:
                    self.frustums[slot] = camera_frustum(camera)
                self.cameras[slot] = camera
                changed = True
            if frame is not self.frames.get(slot):
                if frame is not None and frame.calibrated and frame.depth is not None:
                    self.clouds[slot] = depth_cloud(frame)
                    changed = True
                elif slot in self.clouds:
                    del self.clouds[slot]
                    changed = True
                self.frames[slot] = frame
        if changed:
            self.schedule()

    def reset(self):
        centers = np.asarray([camera.world_from_camera[:3, 3] for camera in self.saved_cameras.values()] + [[0, 0, 0]])
        low, high = centers.min(axis=0), centers.max(axis=0)
        self.target = (low + high) / 2.
        self.distance = max(1.5, np.linalg.norm(high - low) * 1.25)
        self.azimuth, self.elevation = np.radians([-60., 31.])
        self.schedule()

    def start_drag(self, event):
        self.drag = event.x, event.y

    def orbit(self, event):
        x, y = self.drag
        self.azimuth -= (event.x - x) * .008
        self.elevation = np.clip(self.elevation + (event.y - y) * .008, -1.50, 1.50)
        self.start_drag(event)
        self.schedule()

    def pan(self, event):
        x, y = self.drag
        _, right, up, _ = self.view_axes()
        scale = self.distance * .83 / max(1, self.winfo_height())
        self.target += ((x - event.x) * right + (event.y - y) * up) * scale
        self.start_drag(event)
        self.schedule()

    def zoom(self, steps):
        self.distance = np.clip(self.distance * .86 ** steps, .08, 12.)
        self.schedule()

    def view_axes(self):
        azimuth, elevation = self.azimuth, self.elevation
        back = np.array([math.cos(azimuth) * math.cos(elevation), math.sin(azimuth) * math.cos(elevation),
                         math.sin(elevation)])
        right = np.array([-math.sin(azimuth), math.cos(azimuth), 0.])
        return self.target + self.distance * back, right, np.cross(back, right), back

    def schedule(self, _event=None):
        if self.draw_id is None and not self.failed:
            self.draw_id = self.after_idle(self.draw)

    def draw(self):
        self.draw_id = None
        width, height = self.winfo_width(), self.winfo_height()
        if not self.winfo_ismapped() or min(width, height) <= 1:
            return
        scale = min(self.render_scale, MAX_SIZE[0] / width, MAX_SIZE[1] / height)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        eye, right, up, back = self.view_axes()
        half_y = math.tan(math.radians(23.))
        half_x = half_y * size[0] / size[1]
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = [right, up, back]
        view[:3, 3] = -view[:3, :3] @ eye
        try:
            if self.context is None:
                self.context = mujoco.GLContext(*MAX_SIZE)
            with self.context.as_current():
                pixels = self.render_pixels(size, half_x, half_y, view)
        except (RuntimeError, GLError, ValueError):
            logging.exception('Live 3D viewport failed')
            self.failed = True
            self.create_text(width / 2, height / 2, text='3D 렌더링을 시작할 수 없습니다', fill=MUTED)
            return
        image = Image.frombytes('RGB', size, pixels).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if size != (width, height):
            image = image.resize((width, height), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(image)
        self.itemconfigure(self.picture, image=self.photo)
        self.delete('camera-label')
        for (slot, label), color in zip(self.labels.items(), CAMERA_COLORS):
            if slot not in self.frustums:
                continue
            center = self.frustums[slot][0][0] - eye
            depth = -center @ back
            if depth <= .03:
                continue
            x = (1 + center @ right / (depth * half_x)) * width / 2
            y = (1 - center @ up / (depth * half_y)) * height / 2
            if 0 <= x <= width and 0 <= y <= height:
                fill = '#%02x%02x%02x' % tuple(round(255 * c) for c in color)
                self.create_text(x + 5, y - 6, anchor='sw', text=label, fill=fill,
                                 font=('Segoe UI', 9, 'bold'), tags='camera-label')

    def render_pixels(self, size, half_x, half_y, view):
        GL.glViewport(0, 0, *size)
        GL.glClearColor(*self.background, 1.)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        near = .03
        GL.glFrustum(-near * half_x, near * half_x, -near * half_y, near * half_y, near, 20.)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadMatrixf(np.ascontiguousarray(view.T))
        self.draw_scene()
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        return GL.glReadPixels(0, 0, *size, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)

    def draw_scene(self):
        # Axes first: the x and y axes lie on grid lines, and the first line drawn wins the depth test.
        draw_arrays(GL.GL_LINES, self.axes, self.axes_colors)
        GL.glColor3f(.76, .80, .84)
        draw_arrays(GL.GL_LINES, self.grid_points)
        GL.glPointSize(2.)
        for points, colors in self.clouds.values():
            if len(points):
                draw_arrays(GL.GL_POINTS, points, colors)
        for slot, color in zip(self.labels, CAMERA_COLORS):
            if slot in self.frustums:
                GL.glColor3f(*color)
                draw_arrays(GL.GL_LINES, self.frustums[slot][1])

    def close(self):
        if self.draw_id is not None:
            self.after_cancel(self.draw_id)
        if self.context is not None:
            self.context.free()


class WorkspaceView(SceneView):
    """The tables, printed board, shelf, robot hands and tracked hands in calibrated world coordinates."""

    render_scale = 1.25

    def __init__(self, parent, board=None, robots=None):
        """``robots``: {side: (DG-5F MjModel, board-frame 4x4 pose of its mount flange)}."""
        center, half, top, color = WHITE_TABLE
        self.table_center = np.array([*center, top - .01])
        self.table_half_size = np.array([*half, .01])
        self.table_bounds = (self.table_center[:2] - self.table_half_size[:2],
                             self.table_center[:2] + self.table_half_size[:2])
        # The board's printed face defines z=0. Its paper rests on the tabletop.
        white, white_feet = table(center, half, top - .00055, color)
        wood, wood_feet = table(*WOOD_TABLE)
        self.furniture = [*white, *wood, *shelf()]
        self.floor = soft_disc(self.table_center[:2], (2.9, 2.9), FLOOR_Z, FLOOR_RGB, self.background)
        # On the floor below each table and around its feet, and on the wooden top around the shelf.
        self.shadows = []
        for (xy, half_xy, top, _), feet in ((WHITE_TABLE, white_feet), (WOOD_TABLE, wood_feet)):
            xy, half_xy = np.asarray(xy), np.asarray(half_xy)
            self.shadows += footprint_shadows(xy - half_xy, xy + half_xy, top - FLOOR_Z, FLOOR_Z + .0004, (.45, .16))
            self.shadows += [soft_disc(foot, (.06, .06), FLOOR_Z + .0008, (*SHADOW_RGB, .30), (*SHADOW_RGB, 0.))
                             for foot in feet]
        (x0, x1), (y0, y1), _, shelf_top = SHELF
        wood_xy, wood_half = np.asarray(WOOD_TABLE[0]), np.asarray(WOOD_TABLE[1])
        self.shadows += footprint_shadows((x0, y0), (x1, y1), shelf_top - WOOD_TABLE[2], WOOD_TABLE[2] + .0004,
                                          (.06, .30), (wood_xy - wood_half, wood_xy + wood_half))
        t = SHELF_BOARD_M
        self.shadows.append(soft_rect((x0 + t, y0 + t), (x1 - t, y1 - .06), WOOD_TABLE[2] + .0006, .10,
                                      (*SHADOW_RGB, .30)))   # deep inside the lower tier
        self.robots = {side: RobotHand(model, mount) for side, (model, mount) in (robots or {}).items()}
        self.board_surface = self.board_paper = self.board_image = self.board_texture = None
        self.hand_sources = self.mesh_sources = {}
        self.joints = {}
        self.meshes = {}
        self.hand_shadows = []
        super().__init__(parent, {})
        self.set_board(board)

    def set_board(self, board):
        self.board_surface = self.board_paper = self.board_image = None
        if board:
            width, height = board['size_m']
            columns, rows = board['squares']
            gray = board_model(board).generateImage((columns * 96, rows * 96), marginSize=0)
            # Ink and paper colors share the neutral lighting of the table.
            rgb = np.rint(np.array([22, 23, 23]) + gray[..., None] * np.array([.875, .86, .825])).astype(np.uint8)
            self.board_image = Image.fromarray(rgb)
            self.board_surface = np.array([[0., 0., 0.], [width, 0., 0.],
                                           [width, -height, 0.], [0., -height, 0.]], np.float32)
            border = .005
            offsets = np.array([[-border, border], [border, border], [border, -border], [-border, -border]])
            self.board_paper = self.board_surface.copy()
            self.board_paper[:, :2] += offsets
            self.board_paper[:, 2] = -.00023
        self.schedule()

    def reset(self):
        # From behind the operator, who stands at +y facing the robot hands at -y.
        self.target = self.table_center + [.025, -.10, .17]
        self.distance = 1.6
        self.azimuth, self.elevation = np.radians([74., 27.])
        self.schedule()

    def update_robots(self, poses):
        """Pose the robot hands: {side: model qpos (rad)}. A side left out keeps its pose."""
        changed = [self.robots[side].pose(qpos) for side, qpos in poses.items() if side in self.robots]
        if any(changed):
            self.schedule()

    def update_hands(self, joints, meshes):
        if (joints.keys() == self.hand_sources.keys()
                and all(points is self.hand_sources[side] for side, points in joints.items())
                and meshes.keys() == self.mesh_sources.keys()
                and all(mesh is self.mesh_sources[side] for side, mesh in meshes.items())):
            return
        self.hand_sources, self.mesh_sources = joints, meshes
        self.joints = {}
        self.meshes = {}
        self.hand_shadows = []
        for side, points in joints.items():
            palm = points[PALM_LANDMARKS].mean(axis=0)
            height = max(palm[2], 0.)
            center = cast(palm[:2], height)
            low, high = self.table_bounds
            if np.all(low <= center) and np.all(center <= high):
                radii = .038 + .16 * height + .33 * np.ptp(points[:, :2], axis=0)
                alpha = .26 * np.exp(-3.5 * height)
                self.hand_shadows.append(soft_disc(center, radii, .0002,
                                                    (*SHADOW_RGB, alpha), (*SHADOW_RGB, 0.), self.table_bounds))
            mesh = meshes.get(side)
            if mesh is not None:
                try:
                    vertices = mesh.at_pose(points)
                except ValueError:
                    pass
                else:
                    self.meshes[side] = shaded_triangles(vertices, mesh.faces, HAND_RGB[side])
                    continue
            points = np.asarray(points, dtype=np.float32)
            self.joints[side] = points, points[HAND_EDGES].reshape(-1, 3)
        self.schedule()

    def draw_board(self):
        if self.board_surface is None:
            return
        GL.glColor3f(.95, .94, .90)
        draw_arrays(GL.GL_QUADS, self.board_paper)
        if self.board_texture is None:
            self.board_texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.board_texture)
        if self.board_image is not None:
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
            image, level = self.board_image, 0
            while True:
                width, height = image.size
                GL.glTexImage2D(GL.GL_TEXTURE_2D, level, GL.GL_RGB, width, height, 0,
                                GL.GL_RGB, GL.GL_UNSIGNED_BYTE, image.tobytes())
                if image.size == (1, 1):
                    break
                image = image.resize((max(1, width // 2), max(1, height // 2)), Image.Resampling.BOX)
                level += 1
            self.board_image = None
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glColor3f(1., 1., 1.)
        GL.glBegin(GL.GL_QUADS)
        # Image rows start at the board origin and run toward negative world Y.
        for (u, v), point in zip(((0., 0.), (1., 0.), (1., 1.), (0., 1.)), self.board_surface):
            GL.glTexCoord2f(u, v)
            GL.glVertex3fv(point)
        GL.glEnd()
        GL.glDisable(GL.GL_TEXTURE_2D)

    @staticmethod
    def draw_shadows(shadows):
        if shadows:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            for shadow in shadows:
                draw_arrays(GL.GL_TRIANGLES, *shadow)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

    def draw_robots(self):
        for robot in self.robots.values():
            draw_arrays(GL.GL_TRIANGLES, *robot.plate)
        # Lit by GL so that the shading follows the moving links. GL shades in sRGB: these
        # strengths fit lit() on the same key and fill directions (board coordinates, as
        # the view matrix is loaded), with a soft highlight from the key.
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_NORMALIZE)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_TRUE)
        GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, (.52, .52, .52, 1.))
        for light, direction, strength, highlight in ((GL.GL_LIGHT0, KEY, .54, .30), (GL.GL_LIGHT1, FILL, .17, 0.)):
            GL.glEnable(light)
            GL.glLightfv(light, GL.GL_POSITION, (*direction, 0.))
            GL.glLightfv(light, GL.GL_AMBIENT, (0., 0., 0., 1.))
            GL.glLightfv(light, GL.GL_DIFFUSE, (strength, strength, strength, 1.))
            GL.glLightfv(light, GL.GL_SPECULAR, (highlight, highlight, highlight, 1.))
        GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (.45, .45, .45, 1.))
        GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 24.)
        for robot in self.robots.values():
            robot.draw()
        for state in (GL.GL_LIGHT1, GL.GL_LIGHT0, GL.GL_COLOR_MATERIAL, GL.GL_NORMALIZE, GL.GL_LIGHTING):
            GL.glDisable(state)

    def draw_scene(self):
        draw_arrays(GL.GL_TRIANGLES, *self.floor)
        for part in self.furniture:
            draw_arrays(GL.GL_TRIANGLES, *part)
        # After the furniture, which the depth test lets hide them.
        self.draw_shadows(self.shadows)
        self.draw_board()
        self.draw_robots()
        self.draw_shadows(self.hand_shadows)
        for mesh in self.meshes.values():
            draw_arrays(GL.GL_TRIANGLES, *mesh)
        GL.glLineWidth(1.5)
        GL.glPointSize(3.)
        for side, (points, bones) in self.joints.items():
            GL.glColor3f(*HAND_RGB[side])
            draw_arrays(GL.GL_LINES, bones)
            draw_arrays(GL.GL_POINTS, points)
        GL.glLineWidth(1.)
