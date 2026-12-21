"""Start the loopback MANO API on demand on a B200 node."""

import argparse
from contextlib import closing
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from robohand.paths import DATA_ROOT


MIN_FREE_MIB = 4096
STARTUP_TIMEOUT_S = 170


def listening(port):
    with closing(socket.socket()) as probe:
        probe.settimeout(.3)
        return probe.connect_ex(('127.0.0.1', port)) == 0


def available_gpu():
    utilization = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,utilization.gpu,memory.free', '--format=csv,noheader,nounits',
    ], text=True, timeout=10)
    candidates = []
    for line in utilization.splitlines():
        index, busy, free = (field.strip() for field in line.split(','))
        if free.isdigit() and int(free) >= MIN_FREE_MIB:
            candidates.append((int(busy) if busy.isdigit() else 100, -int(free), index))
    if not candidates:
        raise RuntimeError(f'MANO requires a GPU with at least {MIN_FREE_MIB} MiB free.')
    return min(candidates)[2]


def ensure_service(port):
    if listening(port):
        return
    runtime = Path(tempfile.gettempdir()) / f'robohand-mano-{os.getuid()}'
    runtime.mkdir(mode=0o700, exist_ok=True)
    with (runtime / f'{port}.lock').open('ab') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # The starting worker owns the lock. The caller can wait on /health.
            return
        if listening(port):
            return
        gpu = available_gpu()
        root = Path(__file__).resolve().parents[1]
        log = DATA_ROOT / 'logs' / f'mano-api-{socket.gethostname()}-{port}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('ab') as output:
            worker = subprocess.Popen([
                sys.executable, '-u', '-m', 'live_hand_retarget.mano_api', '--port', str(port),
                '--source', str(root / 'third_party/WiLoR'), '--device', 'cuda:0', '--fit-iterations', '3',
            ], cwd=root, env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu}, start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
        print(f'Starting MANO on GPU {gpu}, PID {worker.pid}. Log: {log}', flush=True)
    # The worker inherits the lock, so a second desktop cannot start another copy.
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if worker.poll() is not None:
            raise RuntimeError(f'MANO exited with code {worker.returncode}. See {log}')
        if listening(port):
            return
        time.sleep(.5)
    raise RuntimeError(f'MANO is still starting. See {log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18765)
    args = parser.parse_args()
    try:
        ensure_service(args.port)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
