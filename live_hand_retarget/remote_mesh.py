"""Send one compressed hand crop at a time to the loopback MANO API."""

from dataclasses import dataclass
import http.client
from io import BytesIO
import json
import time
from urllib.parse import urlencode, urlsplit

import cv2
import numpy as np


@dataclass
class MeshReply:
    frame: int
    captured_at: float
    vertices: np.ndarray
    uv: np.ndarray
    faces: np.ndarray
    landmarks: np.ndarray
    roundtrip_ms: float
    server_ms: float
    side: str
    views: int = 1


class MeshClient:
    def __init__(self, endpoint):
        url = urlsplit(endpoint)
        if url.scheme != 'http' or url.hostname != '127.0.0.1' or url.port is None or url.path not in ('', '/'):
            raise ValueError('Use a loopback SSH tunnel URL such as http://127.0.0.1:18765')
        self.connection = http.client.HTTPConnection(url.hostname, url.port, timeout=2.5)
        self.last_response = None

    def close(self):
        self.connection.close()

    def use_port(self, port):
        if self.connection.port != port:
            self.close()
            self.connection = http.client.HTTPConnection('127.0.0.1', port, timeout=self.connection.timeout)
            self.last_response = None

    def predict(self, frame, landmarks, side, *, targets=None, views=2):
        start = time.perf_counter()
        low, high = landmarks.min(axis=0), landmarks.max(axis=0)
        span = max(16., np.max(high - low))
        padding = .65 * span
        origin = np.maximum(np.floor(low - padding), 0).astype(int)
        edge = np.minimum(np.ceil(high + padding), frame.rgb.shape[1::-1]).astype(int)
        x, y = origin
        right, bottom = edge
        crop = frame.rgb[y:bottom, x:right]
        if not crop.size:
            raise ValueError('Hand crop is out of frame')
        shrink = min(1., 384 / max(crop.shape[:2]))
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        if shrink < 1:
            bgr = cv2.resize(bgr, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        scale = np.asarray(bgr.shape[1::-1]) / (edge - origin)
        box_min = np.clip((low - origin) * scale, 0, bgr.shape[1::-1])
        box_max = np.clip((high - origin) * scale, 0, bgr.shape[1::-1])
        if np.min(box_max - box_min) < 8:
            raise ValueError('Hand box is too small for MANO')
        ok, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise ValueError('Hand crop JPEG encoding failed')
        query = urlencode({'side': int(side == 'right'), 'box': ','.join(f'{x:.3f}' for x in (*box_min, *box_max))})
        headers = {'Content-Type': 'image/jpeg'}
        if targets is not None:
            intr = dict(frame.camera.intrinsics)
            intr.update(fx=intr['fx'] * scale[0], fy=intr['fy'] * scale[1],
                        ppx=(intr['ppx'] - x + .5) * scale[0] - .5,
                        ppy=(intr['ppy'] - y + .5) * scale[1] - .5)
            headers['X-MANO-Multiview'] = json.dumps({'joints': targets.tolist(), 'intrinsics': intr, 'views': views},
                                                    separators=(',', ':'), allow_nan=False)
        try:
            # The API closes connections after five idle seconds.
            if self.last_response is not None and time.monotonic() - self.last_response >= 4:
                self.close()
            self.connection.request('POST', '/mesh?' + query, jpeg.tobytes(), headers)
            response = self.connection.getresponse()
            data = response.read(256_001)
            self.last_response = time.monotonic()
            if response.status != 200 or len(data) > 256_000:
                raise ValueError(f'MANO API response HTTP {response.status}')
            with np.load(BytesIO(data), allow_pickle=False) as result:
                vertices, uv, faces = (result[key] for key in ('vertices', 'uv', 'faces'))
                server_ms = float(result['server_ms'])
                views = int(result['views']) if 'views' in result else 1
            if (vertices.shape != (778, 3) or uv.shape != (778, 2) or faces.shape != (1538, 3)
                    or not np.isfinite(vertices).all() or not np.isfinite(uv).all()
                    or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(uv)):
                raise ValueError('Invalid MANO mesh response')
        except (OSError, ValueError, KeyError, http.client.HTTPException):
            self.close()
            raise
        return MeshReply(frame.number, frame.timestamp, vertices, uv / scale + origin, faces, landmarks,
                         (time.perf_counter() - start) * 1e3, server_ms, side, views)
