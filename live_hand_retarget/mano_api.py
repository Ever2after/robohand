"""Loopback-only HTTP API for WiLoR inference over an SSH tunnel."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from robohand.paths import DATA_ROOT
from robohand.recon.wilor import WiLoR


MAX_JPEG_BYTES = 256_000


class ManoServer(HTTPServer):
    def __init__(self, port, model, fitter=None, fit_iterations=3):
        super().__init__(('127.0.0.1', port), ManoHandler)
        self.model = model
        self.fitter = fitter
        self.fit_iterations = fit_iterations

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(5)
        return connection, address


class ManoHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def send_bytes(self, content, mime):
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == '/health':
            self.send_bytes(b'ok\n', 'text/plain')
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != '/mesh':
            self.send_error(404)
            return
        start = time.perf_counter()
        try:
            size = int(self.headers['Content-Length'])
            args = parse_qs(url.query)
            side = int(args['side'][0])
            box = np.asarray([float(value) for value in args['box'][0].split(',')])
            if not 0 < size <= MAX_JPEG_BYTES or side not in (0, 1) or box.shape != (4,) or not np.isfinite(box).all():
                raise ValueError
            jpeg = self.rfile.read(size)
            bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or box[0] < 0 or box[1] < 0 or box[2] > bgr.shape[1] or box[3] > bgr.shape[0]:
                raise ValueError
            if np.min(box[2:] - box[:2]) < 8:
                raise ValueError
        except (KeyError, TypeError, ValueError, cv2.error):
            self.send_error(400, 'Invalid JPEG or hand bounds')
            return
        views = 1
        try:
            payload = self.headers.get('X-MANO-Multiview')
            refine = None
            if payload and self.server.fitter is not None:
                try:
                    targets, weights, camera, view_count = fitting_input(payload)
                except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
                    self.log_error('Invalid multi-view observations; using the RGB crop')
                else:
                    def refine(pose, shape, hand_side):
                        nonlocal views
                        try:
                            joints, mesh, *_ = self.server.fitter.fit(pose, shape, hand_side, targets[None],
                                                                      weights[None], self.server.fit_iterations)
                            vertices = mesh[0]
                            uv, depth = camera.project(vertices)
                            errors = np.linalg.norm(joints[0, weights > 0] - targets[weights > 0], axis=1)
                            if not np.isfinite(uv).all() or np.any(depth <= .05) or np.median(errors) > .05:
                                return None
                        except (ValueError, RuntimeError) as error:
                            self.log_error('Multi-view fitting failed: %s', error)
                            return None
                        views = view_count
                        return vertices, uv.astype(np.float32)

            vertices, uv, faces = self.server.model.mesh_from_box(bgr, box, side, refine=refine)
        except Exception as error:
            self.log_error('WiLoR inference failed: %s', error)
            self.send_error(500, 'WiLoR inference failed')
            return
        server_ms = (time.perf_counter() - start) * 1e3
        result = BytesIO()
        np.savez_compressed(result, vertices=vertices, uv=uv, faces=faces, server_ms=server_ms, views=views)
        self.send_bytes(result.getvalue(), 'application/octet-stream')

    def log_request(self, code='-', size='-'):
        if code != 200:
            super().log_request(code, size)


def fitting_input(payload):
    from robohand.motion.geometry import Camera

    if len(payload) > 8192:
        raise ValueError('Oversized multi-view metadata')
    value = json.loads(payload)
    joints = np.asarray(value['joints'], dtype=np.float32)
    intr = value['intrinsics']
    views = int(value.get('views', 2))
    if (joints.shape != (21, 4) or not np.isfinite(joints).all() or np.max(np.abs(joints[:, :3])) > 5
            or not np.isfinite([intr[k] for k in ('fx', 'fy', 'ppx', 'ppy')]).all()
            or min(intr['fx'], intr['fy']) <= 0 or not 2 <= views <= 6):
        raise ValueError('Invalid multi-view metadata')
    weights = np.where(joints[:, 2] > .05, np.clip(joints[:, 3], 0, 1), 0)
    valid = joints[weights > 0, :3]
    if len(valid) < 8 or np.linalg.matrix_rank(valid - valid.mean(axis=0), tol=.002) < 2:
        raise ValueError('Too few valid multi-view landmarks')
    return joints[:, :3], weights, Camera('primary', intr, np.eye(4), None), views


def warmup_fitter(fitter, iterations):
    """Initialize autograd and the optimizer before accepting a live request."""
    pose = np.broadcast_to(np.eye(3, dtype=np.float32), (1, 15, 3, 3)).copy()
    shape = np.zeros(10, dtype=np.float32)
    joints, _ = fitter.forward(fitter.tensor(pose), fitter.tensor(shape[None]), 1)
    targets = joints.detach().cpu().numpy() + np.asarray([0., 0., .6], dtype=np.float32)
    fitter.fit(pose, shape, 1, targets, np.ones((1, 21), dtype=np.float32), iterations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18765)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--assets', type=Path, default=DATA_ROOT / 'models/wilor')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--fit-iterations', type=int, default=3)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = WiLoR(args.source, args.assets, args.device, 1, detect=False)
    model.mesh_from_box(np.zeros((256, 256, 3), np.uint8), [64, 64, 192, 192], 1)
    fitter = None
    if args.fit_iterations > 0:
        from robohand.recon.mano_fit import Fitter
        fitter = Fitter(args.assets / 'mano_data/mano/MANO_RIGHT.pkl', args.device)
        warmup_fitter(fitter, args.fit_iterations)
    with ManoServer(args.port, model, fitter, args.fit_iterations) as server:
        print(f'MANO API ready on 127.0.0.1:{args.port} ({args.device}, fit iterations={args.fit_iterations})', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
