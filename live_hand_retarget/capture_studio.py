"""Six live cameras, native recording, and bimanual hand retargeting."""

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
import logging
import multiprocessing
from pathlib import Path
from queue import Empty, SimpleQueue
import time
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2
import mujoco
import numpy as np

from robohand.calibration.board import BOARD_SPEC, board_spec, load_calibration
from robohand.calibration.intrinsics import scaled
from robohand.cameras.extra import D435_SLOTS, ExtraCameras, WEBCAM_SIZES, WEBCAM_SLOTS, WebcamRecordingSource
from robohand.cameras.hub import CameraHub
from robohand.cameras.recorder import Recorder
from robohand.motion.geometry import Camera
from robohand.paths import ACTIVE_CALIBRATION, DATA_ROOT, RECORDINGS, configure_logging
from robohand.replay.geometry import camera_rays
from robohand.sim.dg5f import load as load_dg5f

from .calibration import board_layer, calibrate_studio, calibrate_webcam_take
from .dg5f_follow import SIDE_NAMES, mount_pose
from .dg5f_panel import DG5FPanel
from .mesh_tunnel import MeshTunnel
from .multiview import best_frame_group
from .pose import DISPLAY_HOLD_S, LandmarkHold, draw_hand_landmarks
from .remote_mesh import MeshClient, MeshReply
from .retarget import MIRROR_SIDE, Retargeter, mirror_points
from .scene3d import SceneView, WorkspaceMesh, WorkspaceView, workspace_mesh
from .sources import Frame
from .stabilize import PoseStabilizer
from .theme import ACCENT, ACCENT_SOFT, BG, CARD, FONT, MUTED, WARN, apply_theme
from .tracking import MultiHandTracker, SIDES, next_mesh_hand
from .widgets import Tile, card, preview_model, render_joint_frame, render_mano


# A hand display this fresh is live; an older one, kept up to DISPLAY_HOLD_S, reads 유지.
LIVE_S = .35


@dataclass
class MeshPreview:
    reply: MeshReply
    image: np.ndarray
    workspace_mesh: WorkspaceMesh | None


class Studio(tk.Tk):
    def __init__(self, args):
        self.tracker = MultiHandTracker(args.checkpoint)
        self.client = MeshClient(args.mesh_api)
        self.mesh_port = self.client.connection.port
        self.mesh_tunnel = None
        super().__init__()
        self.title('RoboHand Live Capture')
        self.configure(bg=BG)
        apply_theme(self)
        self.geometry('1440x840')
        self.minsize(1080, 610)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.args = args
        self.slots = (*D435_SLOTS, *WEBCAM_SLOTS)
        self.selected = args.depth_slot
        self.extras = ExtraCameras()
        self.extras.webcam_size = WEBCAM_SIZES[args.webcam_size]
        self.extras.preview_fps = 15
        self.recorder = Recorder(CameraHub(), self.extras)
        self.calibration = load_calibration(ACTIVE_CALIBRATION) or {}
        self.geometry_cache = {}
        self.view_history = {slot: deque(maxlen=3) for slot in self.slots}
        self.multiview = tk.BooleanVar(self, True)
        # Mirror mode: the left robot hand follows the right human hand, mirrored, and vice versa.
        self.mirror = tk.BooleanVar(self, True)
        self.mesh_enabled = tk.BooleanVar(self, False)
        self.board_overlay = tk.BooleanVar(self, bool(self.calibration.get('cameras')))
        self.board_layers = {}
        self.calibration_progress = SimpleQueue()
        self.calibration_job = None
        self.calibration_status = ''
        self.lens_progress = SimpleQueue()
        self.lens_job = self.lens_finish = self.lens_started = None
        self.errors = {}
        self.analysis = ThreadPoolExecutor(max_workers=1, thread_name_prefix='hand-tracker')
        self.mesh_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mano-api')
        self.pending = self.pending_mesh = None
        self.pose_stabilizer = PoseStabilizer()
        self.raw_observations = {}
        self.observations = {}
        # Display only: each side's last stabilized hand, outliving the tracker by DISPLAY_HOLD_S.
        self.last_hands = {}
        self.mano_data = {}
        self.mesh_sent = {}
        self.last_mesh_side = None
        self.tracking_epoch = self.pending_epoch = 0
        self.view_landmarks = {}
        self.landmark_hold = LandmarkHold()
        self.pending_reconnect = None
        self.mesh_reconnect_at = None
        self.mesh_status = ''
        self.mesh_retry_at = 0.
        self.last_source = None
        self.retargeters = {}
        self.renderers = {}
        self.robot_poses = {}
        self.robot_data = {}
        self.dg5f_panel = None
        self.results = {key: 0 for key in ('observations', 'poses', 'meshes')}
        self.ready = set()
        self.closing = self.stop_requested = False
        self.after_id = None
        self.build()
        self.reconnect()
        self.tick()

    def build(self):
        bar = ttk.Frame(self, padding=(16, 12, 16, 10))
        bar.pack(fill='x')
        ttk.Label(bar, text='RoboHand Live Capture', style='Title.TLabel').pack(side='left')
        self.source_label = tk.Label(bar, bg=ACCENT_SOFT, fg=ACCENT, font=(FONT, 9, 'bold'), padx=9, pady=3)
        self.source_label.pack(side='left', padx=12)
        self.capture = ttk.Button(bar, text='캡처 시작', command=self.toggle_capture, state='disabled',
                                  style='Danger.TButton', width=10)
        self.capture.pack(side='right')
        self.connect = ttk.Button(bar, text='카메라 다시 연결', command=self.reconnect)
        self.connect.pack(side='right', padx=6)
        self.calibrate = ttk.Button(bar, text='카메라 위치 보정', command=self.start_calibration)
        self.calibrate.pack(side='right')
        self.gpu_connect = ttk.Button(bar, text='GPU 다시 연결', command=self.reconnect_mesh, state='disabled')
        self.gpu_connect.pack(side='right', padx=(0, 6))
        ttk.Separator(bar, orient='vertical').pack(side='right', fill='y', padx=12, pady=3)
        for text, variable, command in (('Multi-view', self.multiview, self.toggle_multiview),
                                        ('거울 모드', self.mirror, self.toggle_mirror),
                                        ('체커보드 겹쳐보기', self.board_overlay, None)):
            ttk.Checkbutton(bar, text=text, variable=variable, command=command).pack(side='right', padx=(10, 0))
        body = ttk.Frame(self, padding=(16, 0))
        body.pack(fill='both', expand=True)
        body.grid_columnconfigure((0, 1), weight=1, uniform='halves')
        body.grid_rowconfigure(0, weight=1)
        self.tabs = ttk.Notebook(body)
        self.tabs.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        rgbd = ttk.Frame(self.tabs, padding=(0, 6, 0, 0))
        rgb = ttk.Frame(self.tabs, padding=(0, 6, 0, 0))
        self.tabs.add(rgbd, text='RGBD · 2대')
        self.tabs.add(rgb, text='RGB · 4대')
        for tab in (rgbd, rgb):
            tab.grid_columnconfigure((0, 1), weight=1, uniform='tiles')
        rgbd.grid_rowconfigure((0, 1), weight=1, uniform='rows')
        rgb.grid_rowconfigure((1, 2), weight=1, uniform='rows')
        lens_controls = ttk.Frame(rgb)
        lens_controls.grid(row=0, column=0, columnspan=2, sticky='ew', padx=3, pady=(0, 3))
        self.lens_button = ttk.Button(lens_controls, text='웹캠 렌즈 보정', command=self.toggle_lens_capture,
                                      style='Small.TButton')
        self.lens_button.pack(side='left')
        self.lens_status = tk.Label(lens_controls, bg=BG, fg=ACCENT, font=(FONT, 9), anchor='w')
        self.lens_status.pack(side='left', fill='x', expand=True, padx=8)
        labels = {slot: f'D435i {index + 1}' for index, slot in enumerate(D435_SLOTS)}
        labels.update({slot: f'OBSBOT {index + 1}' for index, slot in enumerate(WEBCAM_SLOTS)})
        self.tiles = {}
        self.depth_tiles = {}
        for index, slot in enumerate(D435_SLOTS):
            self.tiles[slot] = Tile(rgbd, f'{labels[slot]} · RGB', lambda key=slot: self.select(key))
            self.tiles[slot].grid(row=index, column=0, sticky='nsew', padx=(0, 3), pady=3)
            self.depth_tiles[slot] = Tile(rgbd, f'{labels[slot]} · Depth', lambda key=slot: self.select(key))
            self.depth_tiles[slot].grid(row=index, column=1, sticky='nsew', padx=(3, 0), pady=3)
        for index, slot in enumerate(WEBCAM_SLOTS):
            tile = Tile(rgb, labels[slot], lambda key=slot: self.select(key))
            tile.grid(row=1 + index // 2, column=index % 2, sticky='nsew', padx=3, pady=3)
            self.tiles[slot] = tile
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky='nsew', padx=(8, 0))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=2, uniform='right')
        right.grid_rowconfigure(1, weight=3, uniform='right')
        previews = ttk.Frame(right)
        previews.grid(row=0, column=0, sticky='nsew', pady=(0, 8))
        previews.grid_columnconfigure((0, 1), weight=1, uniform='meshes')
        previews.grid_rowconfigure(0, weight=1)
        self.hand_preview = self.hand_tiles(previews, '손 추적', 0, show_mesh_option=True)
        # As the operator sees the robot hands facing them: the right hand on the left.
        self.robot = self.hand_tiles(previews, 'Tesollo DG-5F-M', 1, order=('right', 'left'))
        spatial = card(right)
        spatial.grid(row=1, column=0, sticky='nsew')
        header = tk.Frame(spatial, bg=CARD)
        header.pack(fill='x', padx=12, pady=(8, 4))
        ttk.Label(header, text='3D 공간', style='Card.Heading.TLabel').pack(side='left')
        self.scene_state = tk.Label(header, bg=CARD, fg=MUTED, font=(FONT, 9), anchor='w')
        self.scene_state.pack(side='left', fill='x', expand=True, padx=10)
        ttk.Button(header, text='시점 초기화', command=lambda: self.active_scene().reset(),
                   style='Small.TButton').pack(side='right')
        self.scene_tabs = ttk.Notebook(spatial, style='Card.TNotebook')
        self.scene_tabs.pack(fill='both', expand=True, padx=8)
        self.scene = SceneView(self.scene_tabs, labels)
        self.scene.set_calibration(self.calibration)
        # Robot hands whose mount is set in dg5f_mount.json stand in the workspace.
        robots = {side: (load_dg5f(side)[0].compile(), mount) for side in SIDES
                  if (mount := mount_pose(side)) is not None}
        self.workspace_scene = WorkspaceView(self.scene_tabs, self.calibration.get('board'), robots)
        self.scene_tabs.add(self.scene, text='깊이 점군')
        self.scene_tabs.add(self.workspace_scene, text='작업대')
        ttk.Label(spatial, text='드래그 회전  ·  휠 확대  ·  우클릭 드래그 이동',
                  style='Card.Muted.TLabel').pack(anchor='w', padx=12, pady=(4, 8))
        # The robot hands stand upright, wrist down, palm toward the operator. Their previews
        # show them that way, from the palm side and a little above (the model's palm faces +x).
        self.robot_view = mujoco.MjvCamera()
        self.robot_view.azimuth, self.robot_view.elevation = 180., -25.
        self.robot_view.distance = .42
        self.robot_view.orthographic = 1
        self.footer = tk.Label(self, bg=BG, fg=MUTED, anchor='w', font=(FONT, 9), padx=16, pady=8)
        self.footer.pack(fill='x')
        self.select(self.selected)

    def active_scene(self):
        return self.workspace_scene if self.scene_tabs.select() == str(self.workspace_scene) else self.scene

    def select(self, slot, reset=False):
        if slot != self.selected or reset:
            self.tracking_epoch += 1
            self.pose_stabilizer.clear()
            self.raw_observations.clear()
            self.observations.clear()
            self.last_hands.clear()
            self.mano_data.clear()
            self.robot_poses.clear()
            self.robot_data.clear()
            self.mesh_sent.clear()
            self.view_landmarks.clear()
            self.landmark_hold.clear()
            self.last_source = None
        self.selected = slot
        self.source_label.configure(text=f'추적 카메라: {slot}')
        for key, tile in (*self.tiles.items(), *self.depth_tiles.items()):
            tile.mark(key == slot)

    def hand_tiles(self, parent, title, column, *, show_mesh_option=False, order=SIDES):
        panel = card(parent)
        panel.grid(row=0, column=column, sticky='nsew', padx=(0, 8) if column == 0 else 0)
        panel.grid_columnconfigure((0, 1), weight=1, uniform='hands')
        panel.grid_rowconfigure(1, weight=1)
        header = tk.Frame(panel, bg=CARD)
        header.grid(row=0, column=0, columnspan=2, sticky='ew', padx=12, pady=(8, 2))
        ttk.Label(header, text=title, style='Card.Heading.TLabel').pack(side='left')
        if show_mesh_option:
            ttk.Checkbutton(header, text='MANO 메시', variable=self.mesh_enabled, command=self.toggle_mesh,
                            style='Card.TCheckbutton').pack(side='right')
        else:
            ttk.Button(header, text='실기 제어', command=self.show_dg5f, style='Small.TButton').pack(side='right')
        tiles = {side: Tile(panel, SIDE_NAMES[side], framed=False) for side in order}
        for index, tile in enumerate(tiles.values()):
            tile.grid(row=1, column=index, sticky='nsew', padx=(8 if index == 0 else 4, 4 if index == 0 else 8),
                      pady=(0, 8))
        return tiles

    def show_dg5f(self):
        if self.dg5f_panel is None:
            self.dg5f_panel = DG5FPanel(self)
        self.dg5f_panel.show()

    def stop_dg5f(self):
        if self.dg5f_panel is not None:
            self.dg5f_panel.stop()

    def update_dg5f(self):
        """Send each tracked hand's retargeted pose (the TESOLLO preview's qpos) to the physical
        hand of the same side. A side that is not tracked sends nothing: that hand holds its pose."""
        if self.dg5f_panel is None:
            return
        for side, pose in self.robot_poses.items():
            robot = self.retargeters.get(side)
            if robot is not None:
                self.dg5f_panel.submit(side, robot.data.qpos, pose.frame.timestamp)

    def reconnect(self):
        if not self.recorder.busy and self.calibration_job is None and self.lens_job is None and not self.closing:
            self.errors.clear()
            self.extras.activate(self.slots)

    def toggle_multiview(self):
        self.tracking_epoch += 1
        self.pose_stabilizer.clear()
        self.raw_observations.clear()
        self.observations.clear()
        self.robot_poses.clear()
        self.mesh_sent.clear()
        self.last_source = None
        for history in self.view_history.values():
            history.clear()

    def toggle_mirror(self):
        """Each robot hand now follows the other human hand: the physical hands hold,
        then ease in at the soft-start speed, as for a hand that just came into view."""
        self.robot_poses.clear()
        self.robot_data.clear()
        if self.dg5f_panel is not None:
            self.dg5f_panel.reacquire()
        logging.info('Mirror mode %s', 'on: left robot <- right hand, right robot <- left hand'
                     if self.mirror.get() else 'off: each robot hand follows the same-side hand')

    def start_calibration(self):
        if (self.recorder.busy or self.calibration_job is not None or self.lens_job is not None or self.closing
                or len(self.ready) != len(self.slots)):
            return
        existing = self.calibration.get('board') or BOARD_SPEC
        size = simpledialog.askfloat('카메라 보정', 'ChArUco 보드 사각형 한 변 (mm)',
                                     initialvalue=existing['square_m'] * 1000, minvalue=1, maxvalue=500, parent=self)
        if size is None:
            return
        if not messagebox.askokcancel('6대 외부 보정', '보드가 6대 화면 모두에서 보이도록 두세요.\n'
                                    '카메라와 보드를 움직이지 마세요. 보정 중 미리보기가 잠시 중단됩니다.', parent=self):
            return
        cameras = self.extras.cameras()
        try:
            spec = board_spec(size, squares=existing['squares'])
            d435 = {slot: cameras[slot].serial for slot in D435_SLOTS}
            webcams = {slot: (cameras[slot].path, cameras[slot].name) for slot in WEBCAM_SLOTS}
        except (KeyError, ValueError) as error:
            self.calibration_status = f'보정 준비 실패: {error}'
            return
        self.calibration_status = '6대 외부 보정 준비 중…'
        self.calibration_job = self.analysis.submit(calibrate_studio, self.extras, d435, webcams,
                                                    spec, self.calibration_progress.put)
        self.refresh_controls()

    def toggle_lens_capture(self):
        if self.lens_job is not None:
            if self.lens_started is not None and not self.lens_finish.done():
                self.lens_finish.set_result(True)
                self.lens_started = None
                self.lens_status.configure(text='웹캠 보정 영상 저장 중…')
                self.refresh_controls()
            return
        if self.recorder.busy or self.calibration_job is not None or self.closing:
            return
        available = self.ready.intersection(WEBCAM_SLOTS)
        if not available:
            return
        existing = self.calibration.get('board') or BOARD_SPEC
        dialog = tk.Toplevel(self, bg=BG)
        dialog.title('웹캠 렌즈 보정')
        dialog.transient(self)
        dialog.resizable(False, False)
        panel = ttk.Frame(dialog, padding=(20, 16))
        panel.pack(fill='both')
        ttk.Label(panel, text='보정할 웹캠', style='Heading.TLabel').pack(anchor='w')
        row = ttk.Frame(panel)
        row.pack(anchor='w', pady=(4, 10))
        selected = {}
        for index, slot in enumerate(WEBCAM_SLOTS, 1):
            selected[slot] = tk.BooleanVar(dialog, slot in available)
            ttk.Checkbutton(row, text=f'OBSBOT {index}', variable=selected[slot],
                            state='normal' if slot in available else 'disabled').pack(side='left', padx=(0, 10))
        size_row = ttk.Frame(panel)
        size_row.pack(anchor='w')
        ttk.Label(size_row, text='ChArUco 사각형 한 변 (mm)').pack(side='left', padx=(0, 8))
        square = tk.StringVar(dialog, f"{existing['square_m'] * 1000:g}")
        field = ttk.Entry(size_row, width=8, textvariable=square)
        field.pack(side='left')
        ttk.Label(panel, text='각 웹캠에서 보드가 화면 중앙과 가장자리를 지나도록 움직이세요.\n'
                              '거리를 바꾸고 좌우·위아래로 기울여 주세요. 확대율과 초점은 고정하세요.',
                  style='Muted.TLabel', justify='left').pack(anchor='w', pady=12)
        buttons = ttk.Frame(panel)
        buttons.pack(fill='x')

        def start():
            slots = [slot for slot, choice in selected.items() if choice.get()]
            if not slots or not set(slots) <= self.ready:
                messagebox.showwarning('웹캠 렌즈 보정', '연결된 웹캠을 한 대 이상 선택하세요.', parent=dialog)
                return
            try:
                square_mm = float(square.get())
                ratio = existing['marker_m'] / existing['square_m']
                spec = board_spec(square_mm, marker_mm=square_mm * ratio, squares=existing['squares'])
            except ValueError:
                messagebox.showwarning('웹캠 렌즈 보정', '사각형 한 변을 1–500 mm 범위로 입력하세요.', parent=dialog)
                return
            dialog.destroy()
            self.lens_finish = Future()
            self.lens_status.configure(text='웹캠 보정 영상 준비 중…')
            self.lens_job = self.analysis.submit(calibrate_webcam_take, self.extras, slots, spec,
                                                 self.lens_finish, self.lens_progress.put)
            self.refresh_controls()

        ttk.Button(buttons, text='촬영 시작', command=start, style='Accent.TButton').pack(side='right')
        ttk.Button(buttons, text='취소', command=dialog.destroy).pack(side='right', padx=8)
        dialog.bind('<Escape>', lambda _event: dialog.destroy())
        dialog.bind('<Return>', lambda _event: start())
        dialog.wait_visibility()
        dialog.grab_set()
        field.focus_set()

    def update_lens_calibration(self):
        while not self.lens_progress.empty():
            phase, value = self.lens_progress.get_nowait()
            if phase == 'recording' and not self.lens_finish.done():
                self.lens_started = value
            elif phase == 'processing':
                self.lens_status.configure(text=value)
        if self.lens_started is not None:
            self.lens_status.configure(text=f'보정 촬영 {time.monotonic() - self.lens_started:.0f}초')
        if self.lens_job is None or not self.lens_job.done():
            return
        job = self.lens_job
        self.lens_job = self.lens_finish = self.lens_started = None
        try:
            result = job.result()
        except Exception as error:
            logging.exception('Webcam video calibration failed')
            self.lens_status.configure(text='보정 실패')
            if not self.closing:
                messagebox.showerror('웹캠 렌즈 보정', str(error), parent=self)
            return
        if result is None or self.closing:
            return
        folder, entries, failures = result
        self.lens_status.configure(text=f'{len(entries)}대 저장 · {len(failures)}대 재촬영 필요' if failures else
                                   f'{len(entries)}대 렌즈 보정 저장됨')
        lines = []
        for index, slot in enumerate(WEBCAM_SLOTS, 1):
            if slot in entries:
                entry = entries[slot]
                lines.append(f"OBSBOT {index} · {entry['views']}장 · RMS {entry['rms_px']:.2f} px")
            elif slot in failures:
                lines.append(f'OBSBOT {index} · {failures[slot]}')
        if entries:
            lines.append('\n새 렌즈 보정을 3D 추적에 적용하려면 카메라 위치 보정을 실행하세요.')
        lines.append(f'\n촬영 영상과 결과\n{folder}')
        self.refresh_controls()
        messagebox.showinfo('웹캠 렌즈 보정 결과', '\n'.join(lines), parent=self)

    def update_calibration(self):
        while True:
            try:
                self.calibration_status = self.calibration_progress.get_nowait()
            except Empty:
                break
        if self.calibration_job is not None and self.calibration_job.done():
            try:
                self.calibration = self.calibration_job.result()
                self.geometry_cache.clear()
                self.board_layers.clear()
                self.board_overlay.set(True)
                self.scene.set_calibration(self.calibration)
                self.workspace_scene.set_board(self.calibration.get('board'))
                self.select(self.selected, reset=True)
                self.toggle_multiview()
                self.calibration_status = '6대 보정 적용 완료'
            except Exception as error:
                logging.exception('Six-camera calibration failed')
                self.calibration_status = f'보정 실패: {error}'
            self.calibration_job = None

    def toggle_mesh(self):
        enabled = self.mesh_enabled.get()
        if self.closing or enabled == (self.mesh_tunnel is not None):
            return
        if enabled:
            self.mesh_tunnel = MeshTunnel(self.mesh_port, self.args.mesh_ssh_host)
            self.reconnect_mesh()
            return
        tunnel, self.mesh_tunnel = self.mesh_tunnel, None
        tunnel.cancel()
        for request in (self.pending_mesh, self.pending_reconnect):
            if request is not None:
                request.cancel()
        self.pending_mesh = self.pending_reconnect = self.mesh_reconnect_at = None
        self.mano_data.clear()
        self.mesh_sent.clear()
        self.last_mesh_side = None
        self.mesh_status = ''
        self.gpu_connect.configure(state='disabled')
        self.mesh_worker.submit(self.disconnect_mesh, tunnel)

    def reconnect_mesh(self):
        if self.mesh_tunnel is not None and self.pending_reconnect is None and not self.closing:
            self.mesh_reconnect_at = None
            self.mesh_status = 'GPU 연결 및 MANO 서버 확인 중…'
            self.pending_reconnect = self.mesh_worker.submit(self.reset_mesh_connection, self.mesh_tunnel)
            self.gpu_connect.configure(state='disabled')

    def reset_mesh_connection(self, tunnel):
        self.client.close()
        self.client.use_port(tunnel.reconnect())

    def disconnect_mesh(self, tunnel):
        self.client.close()
        tunnel.close()

    def toggle_capture(self):
        if self.calibration_job is not None or self.lens_job is not None:
            return
        if self.recorder.busy:
            self.stop_requested = True
            self.recorder.stop()
        elif self.ready == set(self.slots):
            self.stop_requested = False
            keys = [f'{slot}_{kind}' for slot in D435_SLOTS for kind in ('color', 'depth')]
            self.recorder.start(keys, self.args.output,
                                sources={'webcams': WebcamRecordingSource(self.extras, WEBCAM_SLOTS)})
        self.refresh_controls()

    def frame_for_analysis(self, slot, stream, *, with_depth=True):
        image = cv2.cvtColor(stream.image, cv2.COLOR_BGR2RGB) if stream.bgr else stream.image
        camera = self.extras.cameras().get(slot)
        if slot not in D435_SLOTS:
            entry = (self.calibration.get('cameras') or {}).get(slot, {})
            path = getattr(camera, 'path', None)
            if not path or path.casefold() != (entry.get('device_path') or '').casefold() or not entry.get('intrinsics'):
                return Frame(stream.number, stream.received_at, image, None, None)
            board = entry.get('T_board_from_camera')
            if board is None:
                return Frame(stream.number, stream.received_at, image, None, None)
            h, w = image.shape[:2]
            key = (path, w, h)
            if key not in self.geometry_cache:
                try:
                    intrinsics = scaled(entry['intrinsics'], (w, h))
                    self.geometry_cache[key] = (Camera(path, intrinsics, np.asarray(board), camera_rays(intrinsics)), True)
                except ValueError:
                    self.geometry_cache[key] = (None, False)
            geometry, calibrated = self.geometry_cache[key]
            return Frame(stream.number, stream.received_at, image, None, geometry, calibrated)
        packet, info = camera.snapshot() if camera is not None else (None, {})
        if packet is None or 'color_intrinsics' not in info:
            return Frame(stream.number, stream.received_at, image, None, None)
        h, w = packet.color.shape[:2]
        key = (info['serial'], w, h)
        if key not in self.geometry_cache:
            intrinsics = scaled(info['color_intrinsics'], (w, h))
            board = next((entry.get('T_board_from_camera') for entry in (self.calibration.get('cameras') or {}).values()
                          if entry.get('serial') == info['serial']), None)
            self.geometry_cache[key] = (Camera(info['serial'], intrinsics,
                                               np.eye(4) if board is None else np.asarray(board),
                                               camera_rays(intrinsics)), board is not None)
        depth = None
        if with_depth:
            depth = packet.depth.astype(np.float32) * packet.scale
            depth[packet.depth == 65535] = 0.
        stamp = packet.capture_time if packet.capture_time is not None else packet.received_at
        geometry, calibrated = self.geometry_cache[key]
        return Frame(packet.number, stamp, packet.color, depth, geometry, calibrated)

    def consume_results(self):
        self.consume_mesh_results()
        result = self.finished_tracking()
        if result is not None:
            self.apply_tracking(result)

    def consume_mesh_results(self):
        """Take in a finished MANO request or GPU reconnection, and reconnect when it is due."""
        if self.pending_mesh is not None and self.pending_mesh.done():
            try:
                epoch, preview = self.pending_mesh.result()
                if epoch == self.tracking_epoch:
                    self.mano_data[preview.reply.side] = preview
                    if self.pending_reconnect is None:
                        self.mesh_status = 'GPU 연결됨'
                    self.results['meshes'] += 1
            except Exception as error:
                logging.info('MANO request failed: %s', error)
                if self.pending_reconnect is None:
                    self.mesh_status = 'GPU 요청 실패'
                    if isinstance(error, (OSError, HTTPException)):
                        self.mesh_reconnect_at = time.monotonic() + 3.
                self.mesh_retry_at = time.monotonic() + 1.
            self.pending_mesh = None
        if self.pending_reconnect is not None and self.pending_reconnect.done():
            try:
                self.pending_reconnect.result()
                self.mesh_status = 'GPU 연결됨'
                self.mesh_retry_at = 0.
            except (OSError, RuntimeError) as error:
                logging.warning('MANO reconnect failed: %s', error)
                self.mesh_status = 'GPU 연결 재시도 대기'
                self.mesh_reconnect_at = time.monotonic() + 3.
            self.pending_reconnect = None
            self.gpu_connect.configure(state='normal')
        if self.mesh_reconnect_at is not None and time.monotonic() >= self.mesh_reconnect_at:
            self.reconnect_mesh()

    def finished_tracking(self):
        """The tracker's result once it is in, unless tracking was reset since it was asked for."""
        if self.pending is None or not self.pending.done():
            return None
        try:
            result = self.pending.result()
        except Exception:
            logging.exception('Hand tracking failed')
            return None
        finally:
            self.pending = None
        return result if self.pending_epoch == self.tracking_epoch else None

    def apply_tracking(self, result):
        self.view_landmarks = result.landmarks_by_view
        self.results['observations'] += len(result.hands)
        self.raw_observations = result.hands
        self.observations = self.pose_stabilizer.update(result.hands, result.timestamp)
        self.last_hands.update(self.observations)
        self.retarget()
        self.update_dg5f()

    def retarget(self):
        """Pose each robot hand after the tracked hand it follows (in mirror mode the opposite
        one); a robot hand whose human hand is gone keeps its last pose and leaves robot_poses."""
        sources = {(MIRROR_SIDE[side] if self.mirror.get() else side): hand
                   for side, hand in self.observations.items()}
        for side in self.robot_poses.keys() - sources.keys():
            del self.robot_poses[side]
        for side, hand in sources.items():
            if hand is self.robot_poses.get(side):
                continue
            try:
                if side not in self.retargeters:
                    # Self-collision on: the preview and the physical hand never get a pose
                    # with links closer than 1.5 mm (a thumb pressed into the palm drew ~1 A).
                    self.retargeters[side] = Retargeter(side)
                # The mirror image of a left hand is a right hand bent the same way.
                self.retargeters[side].update(hand.points if hand.side == side else mirror_points(hand.points))
            except ValueError:
                continue
            self.robot_poses[side] = hand
            self.results['poses'] += 1

    def schedule_mesh(self, now):
        if (self.mesh_tunnel is None or self.pending_mesh is not None or self.pending_reconnect is not None
                or self.mesh_reconnect_at is not None
                or self.calibration_job is not None or self.lens_job is not None or now < self.mesh_retry_at):
            return
        accepted = {side: raw for side, raw in self.raw_observations.items()
                    if (pose := self.observations.get(side)) is not None and pose.frame is raw.frame}
        hand = next_mesh_hand(accepted, self.mesh_sent, self.last_mesh_side, now)
        if hand is not None:
            self.last_mesh_side = hand.side
            self.pending_mesh = self.mesh_worker.submit(self.request_mesh, hand, self.tracking_epoch, self.mesh_tunnel)

    def render_robot(self, side):
        """The robot hand of ``side`` in its current pose, upright as it is mounted, whatever
        way the human hand it follows is turned: only the fingers move."""
        if side not in self.renderers:
            model = preview_model(side)
            self.renderers[side] = mujoco.Renderer(model, height=240, width=360), model, mujoco.MjData(model)
        renderer, model, data = self.renderers[side]
        data.qpos[:] = self.retargeters[side].data.qpos
        mujoco.mj_kinematics(model, data)
        # Centre between the palm and the thumb, which is on +y for the right hand.
        self.robot_view.lookat[:] = (.03, .04 if side == 'right' else -.04, .15)
        renderer.update_scene(data, camera=self.robot_view)
        return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

    def request_mesh(self, result, epoch, tunnel):
        if tunnel.cancelled.is_set():
            return
        mesh = self.client.predict(result.frame, result.pixels, result.side, targets=result.targets, views=result.views)
        return epoch, MeshPreview(mesh, render_mano(mesh.vertices, mesh.faces),
                                  workspace_mesh(mesh, result))

    def overlay_frame(self, image, frame):
        if not frame.calibrated:
            return image, False
        size = image.shape[1], image.shape[0]
        key = (frame.camera.key, *size)
        if key not in self.board_layers:
            self.board_layers[key] = board_layer(frame.camera, self.calibration.get('board') or BOARD_SPEC, size)
        colors, mask = self.board_layers[key]
        return cv2.copyTo(colors, mask, image.copy()), True

    def render(self, frames):
        now = time.monotonic()
        show_depth = self.tabs.index('current') == 0
        visible = D435_SLOTS if show_depth else WEBCAM_SLOTS
        for slot in visible:
            self.render_camera(slot, frames.get(f'{slot}_color'), now)
        if show_depth:
            self.render_depth(frames)
        if self.active_scene() is self.workspace_scene:
            self.render_workspace(now)
        else:
            camera_count = len(self.scene.frustums)
            depth_count = sum(bool(len(points)) for points, _ in self.scene.clouds.values())
            self.scene_state.configure(text=f'카메라 {camera_count}/6 · 깊이 {depth_count}/2'
                                       if camera_count else '카메라 보정 필요')
        for side in SIDES:
            self.render_hand(side, now)

    def render_camera(self, slot, stream, now):
        """One camera tile: the frame its hands were found in when that is recent, else the
        newest one; its own hands, the fused 3D joints projected where it missed a hand, and
        hands it lost in the last second, held."""
        tile = self.tiles[slot]
        if stream is None or not stream.live:
            tile.show(None)
            tile.state.configure(text='연결 실패' if slot in self.errors else '대기 중', fg=MUTED)
            return
        detection = self.view_landmarks.get(slot)
        if detection is not None:
            self.landmark_hold.add(slot, detection[0].timestamp, detection[1], detection[0].rgb.shape[1::-1])
        displayed = None
        pixels = {}
        projected = set()
        held = set()
        if (detection is not None and now - detection[0].timestamp <= .25
                and abs(stream.received_at - detection[0].timestamp) <= .15):
            displayed, local_pixels = detection
            pixels.update(local_pixels)
        if displayed is not None:
            bgr = cv2.cvtColor(displayed.rgb, cv2.COLOR_RGB2BGR)
        else:
            bgr = stream.image if stream.bgr else cv2.cvtColor(stream.image, cv2.COLOR_RGB2BGR)
        state = f'{stream.fps:.0f} FPS' if stream.fps else '연결됨'
        if displayed is None and (self.board_overlay.get() or self.observations):
            displayed = self.frame_for_analysis(slot, stream, with_depth=False)
        if displayed is not None and displayed.calibrated:
            for side, hand in self.observations.items():
                if (side not in pixels and hand.targets is not None and now - hand.frame.timestamp <= .25
                        and abs(displayed.timestamp - hand.frame.timestamp) <= .08):
                    uv, depth = displayed.camera.project(hand.points)
                    valid = (depth > .05) & (hand.targets[:, 3] > 0)
                    if np.any(valid):
                        pixels[side] = np.where(valid[:, None], uv, np.nan)
                        projected.add(side)
                        self.landmark_hold.add(slot, hand.frame.timestamp, {side: pixels[side]},
                                               displayed.rgb.shape[1::-1], projected=True)
        # A hand this view missed or has not caught up with stays as last seen, for a second.
        for side, (landmarks, was_projected) in self.landmark_hold.recent(slot, now, bgr.shape[1::-1]).items():
            if side not in pixels:
                pixels[side] = landmarks
                held.add(side)
                if was_projected:
                    projected.add(side)
        if self.board_overlay.get():
            bgr, calibrated = self.overlay_frame(bgr, displayed)
            if calibrated:
                state += ' · 보드'
        for side, landmarks in pixels.items():
            bgr = draw_hand_landmarks(bgr, landmarks, projected=side in projected, side=side)
        if pixels:
            state += f' · 손 {len(pixels)}' + (' · 유지' if held else '')
        tile.show(bgr)
        tile.state.configure(text=state, fg=ACCENT)

    def render_depth(self, frames):
        for slot, tile in self.depth_tiles.items():
            depth = frames.get(f'{slot}_depth')
            if depth is not None and depth.live:
                tile.show(cv2.cvtColor(depth.image, cv2.COLOR_RGB2BGR) if not depth.bgr else depth.image)
                tile.state.configure(text=f'{depth.fps:.0f} FPS' if depth.fps else '연결됨', fg=ACCENT)
            else:
                tile.show(None)
                tile.state.configure(text='대기 중', fg=MUTED)

    def render_workspace(self, now):
        hands = {side: hand for side in SIDES
                 if (hand := self.shown_hand(side, now)) is not None and hand.anchored and hand.frame.calibrated}
        joints = {side: hand.points for side, hand in hands.items()}
        meshes = {}
        if self.mesh_enabled.get():
            for side in hands:
                mesh = self.mano_data.get(side)
                if mesh is not None and mesh.workspace_mesh is not None:
                    meshes[side] = mesh.workspace_mesh
        self.workspace_scene.update_hands(joints, meshes)
        if hands:
            text = f'관절 {len(self.workspace_scene.joints)}'
            if self.mesh_enabled.get():
                text += f' · MANO {len(self.workspace_scene.meshes)}'
            if any((raw := self.raw_observations.get(side)) is None or raw.frame is not hand.frame
                   for side, hand in hands.items()):
                text += ' · 위치 유지'
        elif not self.scene.saved_cameras:
            text = '카메라 보정 필요'
        else:
            text = '손의 3D 위치 대기'
        if self.workspace_scene.robots:
            text += ' · 로봇 ' + self.update_workspace_robots()
        self.scene_state.configure(text=text)

    def update_workspace_robots(self):
        """Pose the workspace robot hands as read from the connected hands (센서), else as
        retargeted (시뮬; straight until that side is first tracked); return which."""
        sensed = self.dg5f_panel.measured_qpos() if self.dg5f_panel is not None else {}
        poses, sources = {}, {}
        for side in SIDES:
            if (robot := self.workspace_scene.robots.get(side)) is None:
                continue
            if side in sensed:
                poses[side], sources[side] = sensed[side], '센서'
            else:
                retargeter = self.retargeters.get(side)
                poses[side] = robot.model.qpos0 if retargeter is None else retargeter.data.qpos
                sources[side] = '시뮬'
        self.workspace_scene.update_robots(poses)
        if len(set(sources.values())) == 1:
            return next(iter(sources.values()))
        return ' · '.join(f'{SIDE_NAMES[side]} {source}' for side, source in sources.items())

    def shown_hand(self, side, now):
        """The tracked hand of ``side`` to display: the current one, else the last one seen
        until DISPLAY_HOLD_S after its frame; then None."""
        hand = self.last_hands.get(side)
        return hand if hand is not None and now - hand.frame.timestamp <= DISPLAY_HOLD_S else None

    def render_hand(self, side, now):
        """The hand preview and robot preview of ``side``. Both keep their last picture, marked
        유지, for DISPLAY_HOLD_S after tracking loses the hand, as the physical hand holds its pose."""
        preview = self.hand_preview[side]
        robot = self.robot[side]
        hand = self.shown_hand(side, now)
        mesh = self.mano_data.get(side)
        if hand is None:
            preview.state.configure(text='메시 대기' if self.mesh_tunnel is not None else '대기 중', fg=MUTED)
            preview.show(None)
        elif mesh is not None:
            reply = mesh.reply
            age = round((now - reply.captured_at) * 1000)
            if age <= 350:
                preview.state.configure(text=f'{reply.views}뷰 · {age} ms', fg=WARN)
            else:
                preview.state.configure(text=f'{age / 1000:.1f} s 전', fg=MUTED)
            preview.show(mesh.image)
        else:
            status = '메시 대기' if self.mesh_tunnel is not None else '관절'
            live = hand is self.observations.get(side) and now - hand.frame.timestamp < LIVE_S
            preview.state.configure(text=status if live else f'{status} · 유지', fg=ACCENT)
            preview.show(render_joint_frame(hand))
        pose = self.robot_poses.get(side)
        shown = self.robot_data.get(side)
        if (pose is not None and (shown is None or shown[0] is not pose)
                and now - pose.frame.timestamp <= DISPLAY_HOLD_S):
            self.robot_data[side] = shown = pose, self.render_robot(side)
        if shown is not None and now - shown[0].frame.timestamp <= DISPLAY_HOLD_S:
            followed = shown[0]
            text = '추적 중' if followed is pose and now - followed.frame.timestamp < LIVE_S else '유지'
            if followed.side != side:
                text += ' · 거울'   # follows the other hand, mirrored
            robot.state.configure(text=text, fg=ACCENT)
            robot.show(shown[1])
        else:
            robot.state.configure(text='대기 중', fg=MUTED)
            robot.show(None)

    def refresh_controls(self):
        calibrating = self.calibration_job is not None or self.lens_job is not None
        self.calibrate.configure(state='normal' if not self.recorder.busy and not calibrating
                                 and len(self.ready) == len(self.slots) else 'disabled')
        if self.lens_job is not None:
            self.lens_button.configure(text='촬영 종료·보정', state='normal' if self.lens_started is not None else 'disabled')
        else:
            can_lens = not self.recorder.busy and not calibrating and self.ready.intersection(WEBCAM_SLOTS)
            self.lens_button.configure(text='웹캠 렌즈 보정', state='normal' if can_lens else 'disabled')
        if calibrating:
            self.capture.configure(text='캡처 시작', state='disabled')
            self.connect.configure(state='disabled')
        elif self.recorder.busy:
            can_stop = self.recorder.recording and not self.stop_requested and not self.closing
            label = '캡처 종료' if can_stop else ('저장 중…' if self.stop_requested else '준비 중…')
            self.capture.configure(text=label, state='normal' if can_stop else 'disabled')
            self.connect.configure(state='disabled')
        else:
            self.capture.configure(text='캡처 시작', state='normal' if len(self.ready) == len(self.slots) else 'disabled')
            self.connect.configure(state='normal')
        text = f'카메라 {len(self.ready)}/{len(self.slots)}'
        if self.recorder.recording and self.recorder.started_at:
            text += f'  ·  녹화 {time.monotonic() - self.recorder.started_at:.1f} s'
        elif self.recorder.error:
            text += f'  ·  {self.recorder.error}'
        elif self.recorder.result and self.recorder.folder:
            text += f'  ·  저장됨: {self.recorder.folder}'
        elif self.errors:
            slot, error = next(iter(self.errors.items()))
            text += f'  ·  {slot}: {error}'
        else:
            text += f'  ·  저장 위치: {self.args.output}'
        if self.mesh_status:
            text += f'  ·  {self.mesh_status}'
        if self.multiview.get():
            live = [f'{SIDE_NAMES[side]} {hand.views}/6' for side, hand in self.observations.items()
                    if time.monotonic() - hand.frame.timestamp < .3]
            text += '  ·  Multi-view: ' + (', '.join(live) if live else '손 검출 대기')
        if self.calibration_status:
            text += f'  ·  {self.calibration_status}'
        self.footer.configure(text=text)

    def tick(self):
        self.after_id = None
        self.update_calibration()
        self.update_lens_calibration()
        if self.closing and not self.recorder.busy and self.calibration_job is None and self.lens_job is None:
            self.shutdown()
            return
        if not self.closing:
            self.drain_camera_events()
            frames = self.extras.frames()
            self.ready = {slot for slot in self.slots if (frame := frames.get(f'{slot}_color')) and frame.live}
            try:
                if self.calibration_job is None:
                    self.update_view_history(frames)
                self.consume_results()
                self.schedule_mesh(time.monotonic())
                if self.active_scene() is self.scene:
                    latest = {slot: history[-1] for slot, history in self.view_history.items() if history}
                    self.scene.update_frames(latest if self.calibration_job is None else {})
                self.submit_tracking()
                self.render(frames)
            except (RuntimeError, ValueError):
                logging.exception('Capture preview processing failed')
        while not self.recorder.events.empty():
            self.recorder.events.get()
        self.refresh_controls()
        self.after_id = self.after(50, self.tick)

    def drain_camera_events(self):
        while not self.extras.events.empty():
            event = self.extras.events.get()
            if event[0] == 'error':
                self.errors['카메라 검색'] = event[1]
            elif event[0] == 'devices' and event[1] == 'd435':
                for slot, camera in self.extras.cameras().items():
                    if slot in D435_SLOTS:
                        camera.set_preview_fps(15)
        for slot, kind, value in self.extras.drain_errors():
            if kind == 'error':
                self.errors[slot] = value
            else:
                self.errors.pop(slot, None)

    def update_view_history(self, frames):
        """Keep each camera's last three new frames, with their calibrated geometry."""
        for slot, history in self.view_history.items():
            stream = frames.get(f'{slot}_color')
            if stream is None or not stream.live:
                history.clear()
            elif not history or stream.number != history[-1].number:
                frame = self.frame_for_analysis(slot, stream)
                if not history or frame.number != history[-1].number:
                    history.append(frame)

    def submit_tracking(self):
        """When the tracker is free, give it the selected camera's newest frame (or the first
        live camera's) and, with Multi-view, each other camera's frame closest in time."""
        if self.calibration_job is not None or self.lens_job is not None or self.pending is not None:
            return
        primary = self.selected if self.selected in self.ready else next(
            (slot for slot in self.slots if slot in self.ready), None)
        if primary is None:
            return
        multiview = self.multiview.get()
        if multiview:
            previous = self.last_source[1] if self.last_source and self.last_source[0] == primary else None
            frame, other_frames = best_frame_group(primary, self.view_history, previous, time.monotonic())
        else:
            other_frames = []
            history = self.view_history[primary]
            frame = history[-1] if history and (primary, history[-1].number) != self.last_source else None
        if frame is None:
            return
        matched = dict(other_frames)
        visible = {key: matched.get(key, history[-1]) for key, history in self.view_history.items()
                   if key != primary and history}
        visible[primary] = frame
        self.last_source = (primary, frame.number)
        self.pending_epoch = self.tracking_epoch
        self.pending = self.analysis.submit(self.tracker.observe, primary, visible, multiview,
                                            epoch=self.tracking_epoch)

    def close(self):
        self.stop_dg5f()
        self.closing = self.stop_requested = True
        if self.mesh_tunnel is not None:
            self.mesh_tunnel.cancel()
        if self.lens_finish is not None and not self.lens_finish.done():
            self.lens_finish.set_result(False)
        if self.recorder.busy:
            self.recorder.stop()
        elif self.calibration_job is None and self.lens_job is None:
            self.shutdown()

    def shutdown(self):
        if self.dg5f_panel is not None:
            self.dg5f_panel.close()
        if self.after_id is not None:
            self.after_cancel(self.after_id)
        with self.extras.lock:
            self.extras.generation += 1
        with self.extras.switching:
            cameras = list(self.extras.cameras().values())
            for camera in cameras:
                camera.stop()
            for camera in cameras:
                if camera.thread:
                    camera.thread.join(5)
        self.analysis.shutdown(cancel_futures=True)
        self.mesh_worker.shutdown()
        self.tracker.close()
        self.client.close()
        if self.mesh_tunnel is not None:
            self.mesh_tunnel.close()
        for renderer, _, _ in self.renderers.values():
            renderer.close()
        self.scene.close()
        self.workspace_scene.close()
        self.destroy()


def main():
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth-slot', choices=('d435_1', 'd435_2'), default='d435_2')
    parser.add_argument('--webcam-size', choices=WEBCAM_SIZES, default='1080p')
    parser.add_argument('--checkpoint', type=Path, default=DATA_ROOT / 'models/mediapipe/hand_landmarker.task')
    parser.add_argument('--mesh-api', default='http://127.0.0.1:18765')
    parser.add_argument('--mesh-ssh-host', default='kakao-b200-gpu-2')
    parser.add_argument('--output', type=Path, default=RECORDINGS / 'live_hand_capture')
    args = parser.parse_args()
    configure_logging('live_hand_capture')
    cv2.setNumThreads(1)
    Studio(args).mainloop()


if __name__ == '__main__':
    main()
