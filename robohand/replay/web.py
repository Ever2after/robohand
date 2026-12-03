"""Headless RGB-D replay server. Run: python -m robohand.replay.web."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import threading
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np

from ..devices.manus import FINGER_COLORS, load_manus, skeleton_layout
from ..paths import RECORDINGS, REPO_ROOT, configure_logging
from .reconstruction import MultiSequence
from .overlays import OverlayCatalog
from .web_frame import FramePacket

WEB_ROOT = Path(__file__).with_name("web")
THREE_ROOT = REPO_ROOT / "tracker_studio/web/vendor/three"
CAMERA_COLORS = [(255, 102, 77), (77, 255, 153), (102, 166, 255)]
STATIC_FILES = {
    '/': (WEB_ROOT/'index.html', 'text/html; charset=utf-8'),
    '/app.js': (WEB_ROOT/'app.js', 'text/javascript; charset=utf-8'),
    '/style.css': (WEB_ROOT/'style.css', 'text/css; charset=utf-8'),
    '/replay-ko.woff2': (WEB_ROOT/'replay-ko.woff2', 'font/woff2'),
    **{f'/vendor/{name}': (THREE_ROOT/name, 'text/javascript; charset=utf-8')
       for name in ('three.module.js', 'three.core.js', 'OrbitControls.js')},
}


def query_value(query, key, default=None):
    return query.get(key, [default])[0]


@dataclass(frozen=True)
class FrameQuery:
    index: int
    stride: int
    color: str
    keys: tuple[str, ...]
    near: float | None
    far: float | None
    clean: bool
    analysis: str | None

    @classmethod
    def parse(cls, query, sequence):
        index = int(query_value(query, 'index', 0))
        stride = int(query_value(query, 'stride', 4))
        if not 0 <= index < sequence.count:
            raise ValueError('프레임 범위를 벗어났습니다.')
        if not 1 <= stride <= 16:
            raise ValueError('포인트 간격은 1–16 사이 정수여야 합니다.')
        color = query_value(query, 'color', 'rgb')
        if color not in {'rgb', 'depth', 'camera'}:
            raise ValueError('색상 모드는 rgb, depth, camera 중 하나여야 합니다.')
        default_keys = sequence.calibrated or sequence.camera_keys[:1]
        keys = tuple(key for key in query_value(query, 'cameras', ','.join(default_keys)).split(',') if key)
        if len(keys) != len(set(keys)) or any(key not in sequence.camera_keys for key in keys):
            raise ValueError('알 수 없는 카메라입니다.')
        if sequence.calibrated and any(key not in sequence.calibrated for key in keys):
            raise ValueError('보정이 없는 카메라는 겹쳐 표시할 수 없습니다.')
        if not sequence.calibrated and len(keys) > 1:
            raise ValueError('보정이 없으면 한 카메라씩 재생하세요.')
        near, far = (query_value(query, key) for key in ('near', 'far'))
        near, far = (float(value) if value is not None else None for value in (near, far))
        if any(value is not None and (not np.isfinite(value) or value <= 0) for value in (near, far)):
            raise ValueError('깊이 범위는 양수인 유한값이어야 합니다.')
        if near is not None and far is not None and near >= far:
            raise ValueError('가까운 깊이는 먼 깊이보다 작아야 합니다.')
        return cls(index, stride, color, keys, near, far, query_value(query, 'clean', '1') != '0',
                   query_value(query, 'analysis'))

    def load(self, sequence):
        options = {}
        for key in self.keys:
            near, far = sequence.sequences[key].assumed_range
            options[key] = {'stride': self.stride, 'clean': self.clean,
                            'near': near if self.near is None else self.near,
                            'far': far if self.far is None else self.far}
            if options[key]['near'] >= options[key]['far']:
                raise ValueError('가까운 깊이는 먼 깊이보다 작아야 합니다.')
        pending = {key: sequence.pool.submit(sequence.sequences[key].load, self.index, **config)
                   for key, config in options.items()}
        return {key: future.result() for key, future in pending.items()}


class Replay:
    def __init__(self, folder):
        self.sequence = MultiSequence(folder)
        self.overlays = OverlayCatalog(folder, self.sequence.calibration)
        try:
            path = Path(folder) / "manus.jsonl"
            self.gloves = load_manus(folder, streams=("skeleton",)) if path.is_file() else {}
        except Exception:
            self.sequence.close()
            raise

    def metadata(self, analysis=None, session_id=None):
        seq = self.sequence
        cameras = []
        for i, (key, item) in enumerate(seq.sequences.items()):
            cameras.append({"key": key, "serial": item.info.get("serial"),
                            "color": CAMERA_COLORS[i % len(CAMERA_COLORS)],
                            "approximate": item.approximate, "range_m": item.assumed_range,
                            "calibrated": key in seq.calibrated})
        return {"id": session_id or seq.folder.name, "count": seq.count, "fps": seq.fps,
                "duration_s": seq.count / seq.fps, "cameras": cameras,
                "calibration_origin": seq.calibration_origin,
                "calibration_file": str(seq.calibration_path.relative_to(seq.calibration_path.parent.parent))
                if seq.calibration_path else None,
                "calibration_created_at": (seq.calibration or {}).get("created_at"),
                "board": (seq.calibration or {}).get("board"),
                "has_gloves": bool(self.gloves.get("skeleton")),
                "coordinates": "board" if seq.calibrated else "camera",
                "analyses": self.overlays.runs(), "analysis": self.overlays.info(analysis)}

    def hands_at(self, seconds):
        hands = []
        header = self.gloves.get("header") or {}
        for glove_id, entry in self.gloves.get("skeleton", {}).items():
            times = entry["t_host_s"]
            if not len(times):
                continue
            right = min(int(np.searchsorted(times, seconds)), len(times)-1)
            left = max(0, right-1)
            k = min((left, right), key=lambda i: abs(times[i]-seconds))
            gap = abs(float(times[k])-seconds)
            if gap > .1:
                continue
            points = entry["nodes"][k, :, 1:4].copy()
            points -= points[0]  # separate wrist-relative pane, no invented world alignment
            parents, chains = skeleton_layout(header.get("skeleton_nodes", {}).get(str(glove_id)), len(points))
            hands.append({"id": glove_id, "side": entry["side"], "gap_ms": gap*1000,
                          "points": points.tolist(), "parents": parents,
                          "colors": [FINGER_COLORS.get(chain, "#cfd8e3") for chain in chains]})
        return hands

    def camera_packet(self, packet, key, frame, color_mode):
        sequence = self.sequence
        points = frame.points
        transform = sequence.transforms[key]
        if transform is not None:
            points = points @ transform[:3, :3].T + transform[:3, 3]
        elif not sequence.calibrated:
            points = points[:, [0, 2, 1]].copy()
            points[:, 2] *= -1
        colors = frame.depth_colors if color_mode == 'depth' else frame.rgb_colors
        rgb = np.clip(np.rint(colors*255), 0, 255).astype(np.uint8)
        if color_mode == 'camera':
            rgb[:] = CAMERA_COLORS[sequence.camera_keys.index(key) % len(CAMERA_COLORS)]
        return {'key': key, 'count': len(points), 'approximate': frame.approximate,
                'positions': packet.array(points, '<f4'), 'colors': packet.array(rgb, 'u1'),
                'image': packet.preview(frame.color_image), 'depth_image': packet.preview(frame.depth_image)}

    def frame(self, query):
        sequence = self.sequence
        request = FrameQuery.parse(query, sequence)
        frames = request.load(sequence)
        packet = FramePacket()
        cameras = [self.camera_packet(packet, key, frame, request.color) for key, frame in frames.items()]
        overlay = self.overlays.frame(request.index, request.analysis)
        models = [packet.mesh(item) for item in overlay.pop('meshes')]
        comparisons = []
        for item in overlay.pop('comparisons'):
            image = item.copy()
            data = image.pop('data')
            comparisons.append({**image, **packet.image(data)})
        seconds = request.index / sequence.fps
        return packet.finish({'index': request.index, 'time_s': seconds, 'cameras': cameras,
                              'hands': self.hands_at(seconds), 'models': models,
                              'fitting': overlay, 'comparisons': comparisons})

    def close(self):
        self.sequence.close()


def recording_folders(root, folder=None):
    root = Path(root).resolve()
    if folder:
        directories = [Path(folder).resolve()]
    else:
        manifests = [*root.glob('*/session.json'), *root.glob('*/*/session.json')]
        directories = sorted((path.parent for path in manifests), key=lambda directory: (directory.name, directory))
    recordings = {}
    for directory in directories:
        try:
            manifest = json.loads((directory/'session.json').read_text(encoding='utf-8'))
        except (ValueError, OSError):
            logging.warning('Skipping invalid recording: %s', directory)
            continue
        if manifest.get('status') != 'complete' or not any(k.endswith('_depth') for k in manifest.get('tracks', {})):
            continue
        session = directory.name if folder else directory.relative_to(root).as_posix()
        recordings[session] = directory
    return recordings


class ReplayStore:
    def __init__(self, root, folder=None):
        self.folders = recording_folders(root, folder)
        self.cache = OrderedDict()
        self.lock = threading.Lock()

    @contextmanager
    def recording(self, session=None):
        session = next(reversed(self.folders), '') if session is None else session
        with self.lock:
            yield session, self.get(session)

    def get(self, session):
        # Caller holds lock until the request ends so eviction cannot close an active decoder.
        if session not in self.folders:
            raise KeyError("녹화를 찾을 수 없습니다.")
        if session not in self.cache:
            self.cache[session] = Replay(self.folders[session])
            while len(self.cache) > 2:
                _, old = self.cache.popitem(last=False)
                old.close()
        self.cache.move_to_end(session)
        return self.cache[session]

    def close(self):
        for item in self.cache.values():
            item.close()
        self.cache.clear()


class ReplayServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, address, store):
        self.store = store
        super().__init__(address, Handler)

    def server_close(self):
        super().server_close()
        with self.store.lock:
            self.store.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        logging.info(fmt, *args)

    def send(self, data, mime="application/json", status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def response(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        query = parse_qs(url.query, keep_blank_values=True)
        store = self.server.store
        if path == '/api/sessions':
            return json.dumps({'sessions': list(store.folders)}).encode(), 'application/json'
        if path in {'/api/session', '/api/frame'}:
            with store.recording(query_value(query, 'session')) as (session, replay):
                if path == '/api/session':
                    metadata = replay.metadata(query_value(query, 'analysis'), session_id=session)
                    return json.dumps(metadata).encode(), 'application/json'
                return replay.frame(query), 'application/octet-stream'
        if path not in STATIC_FILES:
            raise KeyError('페이지를 찾을 수 없습니다.')
        file, mime = STATIC_FILES[path]
        return file.read_bytes(), mime

    def do_GET(self):
        status = HTTPStatus.OK
        try:
            data, mime = self.response()
        except (ValueError, KeyError, OSError) as error:
            status = HTTPStatus.NOT_FOUND if isinstance(error, (KeyError, FileNotFoundError)) else HTTPStatus.BAD_REQUEST
            data = json.dumps({'error': str(error)}, ensure_ascii=False).encode()
            mime = 'application/json'
        except Exception:
            logging.exception('Replay request failed')
            status = HTTPStatus.INTERNAL_SERVER_ERROR
            data, mime = b'{"error":"Replay failed; check data/logs/depth_web.log"}', 'application/json'
        # A slow browser must never hold a decoder open or block other requests.
        try:
            self.send(data, mime, status)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", help="single session folder; default: all recordings")
    parser.add_argument("--recordings", type=Path, default=RECORDINGS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    configure_logging("depth_web")
    cv2.setNumThreads(1)
    store = ReplayStore(args.recordings, args.folder)
    if not store.folders:
        parser.error(f"녹화가 없습니다: {args.recordings}. 먼저 python -m robohand.tools.download_data 실행")
    server = ReplayServer((args.host, args.port), store)
    print(f"Depth Replay 3D: http://{args.host}:{server.server_port} ({len(store.folders)} sessions)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
