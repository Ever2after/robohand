"""Reconnect the Windows MANO client's local OpenSSH port forward."""

from contextlib import closing
import http.client
import socket
import subprocess
import tempfile
from threading import Event
import time


B200_HOSTS = {'kakao-b200-gpu-1', 'kakao-b200-gpu-2'}


def local_port(preferred):
    with closing(socket.socket()) as probe:
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind(('127.0.0.1', preferred))
        except OSError:
            probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


class MeshTunnel:
    def __init__(self, port, ssh_host, remote_port=18765):
        self.preferred_port = port
        self.port = port
        self.ssh_host = ssh_host
        self.remote_port = remote_port
        self.process = None
        self.cancelled = Event()

    def healthy(self):
        with closing(http.client.HTTPConnection('127.0.0.1', self.port, timeout=1.0)) as connection:
            try:
                connection.request('GET', '/health', headers={'Connection': 'close'})
                response = connection.getresponse()
                return response.status == 200 and response.read(32).strip() == b'ok'
            except (OSError, http.client.HTTPException):
                return False

    def reconnect(self):
        if self.cancelled.is_set():
            raise RuntimeError('GPU 연결이 취소되었습니다.')
        # An already-working tunnel can be shared with clients outside the studio.
        if self.healthy():
            return self.port
        self.close()
        if self.cancelled.is_set():
            raise RuntimeError('GPU 연결이 취소되었습니다.')
        self.port = local_port(self.preferred_port)
        forward = f'127.0.0.1:{self.port}:127.0.0.1:{self.remote_port}'
        managed = self.ssh_host in B200_HOSTS
        command = [
            'ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ConnectionAttempts=2',
            '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=20',
            '-o', 'ServerAliveCountMax=3', '-L', forward, '--', self.ssh_host,
        ]
        if managed:
            # Keep this SSH session open through stdin after the launcher exits.
            command.append('cd ~/data-1/jusang/robohand && '
                           f'.venv-wilor/bin/python -m live_hand_retarget.mesh_service --port {self.remote_port} '
                           '&& exec cat >/dev/null')
        else:
            command.insert(1, '-N')
        with tempfile.TemporaryFile() as log:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE if managed else subprocess.DEVNULL,
                                            stdout=log, stderr=log,
                                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            deadline = time.monotonic() + (195 if managed else 20)
            ready = False
            try:
                while not self.cancelled.is_set() and self.process.poll() is None and time.monotonic() < deadline:
                    if self.healthy():
                        ready = True
                        return self.port
                    self.cancelled.wait(.6)
            finally:
                if not ready:
                    self.close()
            end = log.seek(0, 2)
            log.seek(max(0, end - 4096))
            detail = log.read().decode(errors='replace').strip()
        if self.cancelled.is_set():
            raise RuntimeError('GPU 연결이 취소되었습니다.')
        raise RuntimeError(f'{self.ssh_host}: MANO API 연결 실패' + (f'\n{detail}' if detail else ''))

    def cancel(self):
        self.cancelled.set()

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdin is not None:
            process.stdin.close()
