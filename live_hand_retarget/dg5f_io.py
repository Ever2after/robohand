"""Modbus-TCP client for the Tesollo DG-5F-M in Operator (user) Mode.

Register map: Tesollo Delto Gripper Control Manual v2.0.0, section 2.2.
Writing the 20 target registers while the system is running moves the hand;
no separate trigger is needed. Each axis reaches its new target in the
"target duration" time (holding registers 27-46).
"""

from dataclasses import dataclass
import socket
import struct
import time

import numpy as np


# Each hand is on its own port of the dual X540 card (both link-local 169.254/16).
HOSTS = {'right': '169.254.186.72', 'left': '169.254.186.73'}
HOST = HOSTS['right']
PORT = 502
PRODUCTS = {0x5F22: 'right', 0x5F12: 'left'}
ANGLE = np.deg2rad(.1)    # one position register unit
TIMEOUT = .5           # per request; a busy controller can answer late

# Holding registers (FC 03 / 06 / 16)
SYSTEM = 0          # 0 stop (servo off), 1 run
TEACH = 2           # 0 off
TARGETS = 7         # 7..26, motor 1..20 target, 0.1 deg, [-1800, 1800]
DURATIONS = 27      # 27..46, motor 1..20 time to reach target, ms, [0, 30000]
GAIN_MODE = 85      # 0 PD, 1 PID; followed by 20 P (x10), 20 D (x10), 20 I (x1000), 20 I limit (x100)
GRASP = 292         # 0 release
CURRENT_MODE = 389  # 0 position control
TORQUE_LIMIT = 443  # 1 torque limit on
# Input registers (FC 04)
ERROR_CODE = 116


class HandError(RuntimeError):
    pass


@dataclass(frozen=True)
class Gains:
    """Position-loop gains, the same for all 20 motors. Not stored: a controller
    restart brings back the factory values (PD, P 1.0, D 3.0, I 0)."""
    p: float = 1.
    d: float = 3.
    i: float = 0.
    i_limit: float = 0.

    SCALES = (10, 10, 1000, 100)

    def registers(self):
        values = [int(np.clip(round(v * k), 0, 30000)) for v, k in zip(
            (self.p, self.d, self.i, self.i_limit), self.SCALES)]
        return [int(values[2] > 0)] + [v for v in values for _ in range(20)]

    @classmethod
    def from_registers(cls, data):
        """Gains of motor 1 and whether all 20 motors agree."""
        data = np.asarray(data)
        blocks = data[1:].reshape(4, 20)
        same = bool(np.all(blocks == blocks[:, :1]))
        return cls(*(float(blocks[k, 0] / scale) for k, scale in enumerate(cls.SCALES))), int(data[0]), same

    def __str__(self):
        mode = 'PID' if self.i > 0 else 'PD'
        return f'{mode} P {self.p:g} D {self.d:g} I {self.i:g} I limit {self.i_limit:g}'


FACTORY_GAINS = Gains()


@dataclass(frozen=True)
class Feedback:
    product: int
    firmware: int
    moving: bool
    position: np.ndarray     # rad, motor order 1..20
    current_ma: np.ndarray
    speed_rpm: np.ndarray
    temperature: np.ndarray  # deg C


def _recv(sock, count, deadline):
    result = bytearray()
    while len(result) < count:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('DG-5F 응답 시간 초과')
        sock.settimeout(remaining)
        part = sock.recv(count - len(result))
        if not part:
            raise HandError('DG-5F 연결 종료')
        result.extend(part)
    return bytes(result)


class OperatorHand:
    def __init__(self, host=HOST):
        self.socket = socket.create_connection((host, PORT), timeout=TIMEOUT)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sequence = 0

    def close(self):
        self.socket.close()

    def request(self, function, payload):
        self.sequence = (self.sequence + 1) & 0xffff
        header = struct.pack('>HHHBB', self.sequence, 0, len(payload) + 2, 1, function)
        deadline = time.monotonic() + TIMEOUT
        self.socket.sendall(header + payload)
        seq, proto, length, unit = struct.unpack('>HHHB', _recv(self.socket, 7, deadline))
        if (seq, proto, unit) != (self.sequence, 0, 1) or not 2 <= length <= 254:
            raise HandError('Modbus 응답 헤더 불일치')
        code, *data = _recv(self.socket, length - 1, deadline)
        if code == function | 0x80:
            raise HandError(f'Modbus 예외 응답 (기능 {function}, 코드 {data[0] if data else "?"})')
        if code != function:
            raise HandError(f'Modbus 응답 코드 {code:#04x}')
        return bytes(data)

    def read(self, function, address, count):
        response = self.request(function, struct.pack('>HH', address, count))
        if len(response) != 1 + count * 2 or response[0] != count * 2:
            raise HandError('Modbus 레지스터 응답 길이 불일치')
        return np.frombuffer(response, dtype='>i2', offset=1).astype(int)

    def write(self, address, value):
        payload = struct.pack('>Hh', address, int(value))
        if self.request(6, payload) != payload:
            raise HandError(f'레지스터 {address} 쓰기 응답 불일치')

    def write_many(self, address, values):
        values = [int(v) for v in values]
        head = struct.pack('>HH', address, len(values))
        payload = head + bytes([2 * len(values)]) + struct.pack(f'>{len(values)}h', *values)
        if self.request(16, payload) != head:
            raise HandError(f'레지스터 {address}–{address + len(values) - 1} 쓰기 응답 불일치')

    # High-level helpers -------------------------------------------------

    def feedback(self):
        data = self.read(4, 0, 66 + 20)
        if data[0] not in PRODUCTS:
            raise HandError(f'DG-5F-M 모델 ID가 아님 ({data[0]:#06x})')
        return Feedback(int(data[0]), int(data[1]), bool(data[2]), data[6:26] * ANGLE,
                        data[26:46], data[46:66], data[66:86] / 10.)

    def error_code(self):
        return int(self.read(4, ERROR_CODE, 1)[0])

    def running(self):
        return bool(self.read(3, SYSTEM, 1)[0])

    def prepare_position_control(self):
        """Position mode, no teach/grasp, torque limit on (protects the motors)."""
        if self.read(3, TEACH, 1)[0]:
            self.write(TEACH, 0)
        if self.read(3, GRASP, 1)[0]:
            self.write(GRASP, 0)
        if self.read(3, CURRENT_MODE, 1)[0]:
            self.write(CURRENT_MODE, 0)
        if self.read(3, TORQUE_LIMIT, 1)[0] != 1:
            self.write(TORQUE_LIMIT, 1)

    def gains(self):
        return Gains.from_registers(self.read(3, GAIN_MODE, 81))

    def set_gains(self, gains):
        self.write_many(GAIN_MODE, gains.registers())

    def set_durations(self, milliseconds):
        self.write_many(DURATIONS, [int(np.clip(milliseconds, 0, 30000))] * 20)

    def targets(self, ticks):
        ticks = np.asarray(ticks)
        if ticks.shape != (20,):
            raise HandError('DG-5F 목표는 20개여야 합니다')
        self.write_many(TARGETS, np.clip(ticks, -1800, 1800))

    def system(self, enabled):
        self.write(SYSTEM, int(bool(enabled)))
