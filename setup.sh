#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
"${PYTHON:-python3}" -m venv .venv
.venv/bin/python -m pip install -r requirements-replay.txt
printf '\nSetup complete. Download data: .venv/bin/python -m robohand.tools.download_data\nReplay: ./replay.sh\n'
