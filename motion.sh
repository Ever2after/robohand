#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -x .venv-motion/bin/python ]]; then
  printf 'Run ./setup-motion.sh first.\n' >&2
  exit 1
fi
exec .venv-motion/bin/python -u -m robohand.motion.pipeline "$@"
