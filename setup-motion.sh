#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
"${PYTHON:-python3}" -m venv --system-site-packages .venv-motion
.venv-motion/bin/python -m pip install -r requirements-motion.txt
mkdir -p third_party
if [[ ! -d third_party/sam3/.git ]]; then
  git clone https://github.com/facebookresearch/sam3.git third_party/sam3
fi
git -C third_party/sam3 checkout 31cb7e624e4fe95301b1be1d4e809111593d2e45
.venv-motion/bin/python -m pip install --no-deps -e third_party/sam3
if [[ ! -d third_party/FAH/.git ]]; then
  git clone https://github.com/noahcao/FAH.git third_party/FAH
fi
git -C third_party/FAH checkout 2b13dd9c7fc04ad173a76ab89beac9266d2d59ac
.venv-motion/bin/python -m pip install --no-deps -e third_party/FAH mediapipe==0.10.21
printf '\nDownload authorized checkpoints with:\n'
printf '.venv-motion/bin/python -m robohand.tools.prepare_motion_assets all\n'
printf 'Check assets: ./motion.sh configs/motion_latest.json --doctor\n'
