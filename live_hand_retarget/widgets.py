"""Studio building blocks: bordered cards, picture tiles, and the hand and robot preview images."""

import tkinter as tk

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageTk

from robohand.sim.dg5f import load as load_dg5f

from .pose import draw_hand_landmarks
from .theme import ACCENT, BORDER, CARD, FONT, MUTED, TEXT, VIEW, VIEW_BGR, VIEW_GL


PREVIEW_PIXELS_PER_METER = 800.


def preview_pixels(points):
    center = (points.min(axis=0) + points.max(axis=0)) * .5
    return np.rint((points - center)[:, :2] * PREVIEW_PIXELS_PER_METER + [180, 120]).astype(np.int32)


def render_joint_frame(hand):
    points = hand.points
    if hand.anchored:
        points = points @ hand.frame.camera.world_from_camera[:3, :3]
    canvas = np.full((240, 360, 3), VIEW_BGR, dtype=np.uint8)
    return draw_hand_landmarks(canvas, preview_pixels(points), side=hand.side, line_width=4)


def render_mano(vertices, faces):
    """Shade the MANO triangles in the tracking camera's orientation."""
    canvas = np.full((240, 360, 3), VIEW_BGR, dtype=np.uint8)
    pixels = preview_pixels(vertices)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    light = np.array([-.35, -.45, -.82])
    brightness = .35 + .65 * np.abs(normals @ light) / np.maximum(np.linalg.norm(normals, axis=1), 1e-8)
    colors = (brightness[:, None] * [102, 191, 250]).astype(int)
    for index in np.argsort(triangles[:, :, 2].mean(axis=1))[::-1]:
        cv2.fillConvexPoly(canvas, pixels[faces[index]], tuple(map(int, colors[index])), lineType=cv2.LINE_AA)
    return canvas


def preview_model(side):
    """The DG-5F model of ``side`` for its preview: the retargeter's joints, on the theme's
    background (a flat sky) and lit for a light page."""
    spec = load_dg5f(side)[0]
    spec.add_texture(name='preview_background', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=VIEW_GL, rgb2=VIEW_GL, width=8, height=8)
    model = spec.compile()
    model.vis.headlight.ambient[:] = (.42, .42, .42)
    model.vis.headlight.diffuse[:] = (.80, .80, .80)
    return model


def card(parent):
    """A white panel with a hairline border."""
    return tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER, highlightcolor=BORDER)


class Tile(tk.Frame):
    """A titled picture with a status on the right. A ``framed`` tile has a border that
    ``mark`` colors to show the selected camera."""

    def __init__(self, parent, title, command=None, *, framed=True):
        super().__init__(parent, bg=CARD, highlightbackground=BORDER if framed else CARD,
                         highlightthickness=2 if framed else 0)
        header = tk.Frame(self, bg=CARD)
        header.pack(fill='x', padx=10, pady=(6, 4))
        heading = tk.Label(header, text=title, bg=CARD, fg=TEXT, font=(FONT, 10, 'bold'))
        heading.pack(side='left')
        # Anchored right: a status too long for a narrow tile loses its start, not its end.
        self.state = tk.Label(header, bg=CARD, fg=MUTED, font=(FONT, 9), anchor='e')
        self.state.pack(side='right', fill='x', expand=True, padx=(8, 0))
        self.canvas = tk.Canvas(self, width=1, height=1, bg=VIEW, highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=6 if framed else 0, pady=(0, 6 if framed else 0))
        self.picture = self.canvas.create_image(0, 0)
        self.placeholder = self.canvas.create_text(0, 0, fill=MUTED, text='영상 대기 중', font=(FONT, 10))
        self.canvas.bind('<Configure>', self._center)
        self.photo = None
        if command is not None:
            for widget in (self, header, heading, self.state, self.canvas):
                widget.bind('<Button-1>', lambda _event: command())

    def _center(self, event):
        for item in (self.picture, self.placeholder):
            self.canvas.coords(item, event.width // 2, event.height // 2)

    def mark(self, selected):
        self.configure(highlightbackground=ACCENT if selected else BORDER)

    def show(self, image):
        if image is None:
            self.photo = None
            self.canvas.itemconfigure(self.picture, image='')
            self.canvas.itemconfigure(self.placeholder, state='normal')
            return
        h, w = image.shape[:2]
        scale = min(max(2, self.canvas.winfo_width()) / w, max(2, self.canvas.winfo_height()) / h)
        resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        self.canvas.itemconfigure(self.picture, image=self.photo)
        self.canvas.itemconfigure(self.placeholder, state='hidden')
