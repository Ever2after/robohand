#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.0}"
export MAX_JOBS="${MAX_JOBS:-4}"
export FORCE_CUDA=1
"${PYTHON:-python3}" -m venv --system-site-packages .venv-sam3d
sam3d_python="$PWD/.venv-sam3d/bin/python"
"$sam3d_python" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
"$sam3d_python" -m pip install -r requirements-sam3d.txt setuptools wheel
"$sam3d_python" -m pip install --no-build-isolation --no-deps \
  'nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae' \
  'moge @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b' \
  'utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3913c65d81e05e47b9f367250cf8c0f7462a0900'

mkdir -p third_party
if [[ ! -d third_party/pytorch3d/.git ]]; then
  git clone https://github.com/facebookresearch/pytorch3d.git third_party/pytorch3d
fi
git -C third_party/pytorch3d checkout ddfc55127fed1a74514cd24db08a7c2e62e76b08
"$sam3d_python" -m pip install --no-build-isolation --no-deps ./third_party/pytorch3d

if [[ ! -d third_party/sam-3d-objects/.git ]]; then
  git clone https://github.com/facebookresearch/sam-3d-objects.git third_party/sam-3d-objects
fi
git -C third_party/sam-3d-objects checkout f91db411c50efee93d8db7aeb323885650f6f722

# Keep the official DINOv2 source in the Hub cache so model initialization does
# not depend on GitHub's unauthenticated API quota.
data_root="${ROBOHAND_DATA:-$PWD/data}"
dino="${TORCH_HOME:-$data_root/models/torch}/hub/facebookresearch_dinov2_main"
if [[ ! -f "$dino/hubconf.py" ]]; then
  mkdir -p "$(dirname "$dino")"
  git clone https://github.com/facebookresearch/dinov2.git "$dino"
  git -C "$dino" checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
fi

# FlexiCubes uses Kaolin for tensor validation. The checked-in compatibility
# function supplies that check without installing a second Torch/CUDA stack.
"$sam3d_python" - <<'PY'
from pathlib import Path

path = next(Path('third_party/sam-3d-objects/sam3d_objects').rglob('flexicubes.py'))
original = 'from kaolin.utils.testing import check_tensor'
replacement = 'from robohand.motion.sam3d_compat import check_tensor'
source = path.read_text()
if original in source:
    path.write_text(source.replace(original, replacement))
elif replacement not in source:
    raise RuntimeError(f'Unexpected FlexiCubes source: {path}')
PY
"$sam3d_python" -m pip install --no-deps -e third_party/sam-3d-objects

# Open3D imports the GL loader even in the offline worker. Ubuntu's packages
# can be extracted inside the workspace when the system loader is unavailable.
if ! "$sam3d_python" -c 'from ctypes import CDLL; CDLL("libGL.so.1")' 2>/dev/null; then
  if [[ ! -e data/runtime/root/usr/lib/x86_64-linux-gnu/libGL.so.1 ]]; then
    mkdir -p data/runtime/root data/runtime/debs
    (cd data/runtime/debs && apt-get download libgl1 libglx0 libglvnd0)
    for package in data/runtime/debs/*.deb; do
      dpkg-deb -x "$package" data/runtime/root
    done
  fi
fi
export LD_LIBRARY_PATH="$PWD/data/runtime/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
LIDRA_SKIP_INIT=true "$sam3d_python" -c 'from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap'
