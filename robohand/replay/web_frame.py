"""Aligned binary sections shared with the replay browser's typed arrays."""

import json
import struct

import cv2
import numpy as np


class FramePacket:
    def __init__(self):
        self.payload = bytearray()

    def add(self, data):
        self.payload.extend(b'\0' * (-len(self.payload) % 4))
        offset = len(self.payload)
        self.payload.extend(data)
        return offset

    def array(self, values, dtype):
        return self.add(np.asarray(values, dtype=dtype).tobytes())

    def image(self, data):
        return {'offset': self.add(data), 'bytes': len(data)}

    def preview(self, rgb):
        thumbnail = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(thumbnail, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            raise OSError('미리보기 인코딩 실패')
        return self.image(encoded.tobytes())

    def mesh(self, entry):
        metadata = entry.copy()
        vertices, faces, colors = (metadata.pop(key) for key in ('vertices', 'faces', 'colors'))
        return {**metadata, 'count': len(vertices), 'triangle_count': len(faces),
                'positions': self.array(vertices, '<f4'), 'faces': self.array(faces, '<u4'),
                'colors': self.array(colors, 'u1')}

    def finish(self, metadata):
        header = json.dumps(metadata, separators=(',', ':')).encode()
        header += b' ' * (-len(header) % 4)
        return struct.pack('<I', len(header)) + header + self.payload
