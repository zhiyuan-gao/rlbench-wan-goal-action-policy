#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_INIT="${CONDA_INIT:-/raid/home/than/CONDA_INIT.sh}"
VLA_CONDA_ENV="${VLA_CONDA_ENV:-vla-dinov2}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
TORCH_CUDA_SPEC="${TORCH_CUDA_SPEC:-pytorch-cuda=12.1}"
INSTALL_TORCH="${INSTALL_TORCH:-1}"

# The MKL activation hook shipped with libblas-mkl expands these variables
# without a default. Define them so the hook also works under strict shells.
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-}"
export CONDA_MKL_INTERFACE_LAYER_BACKUP="${CONDA_MKL_INTERFACE_LAYER_BACKUP:-}"

if [[ -f "${CONDA_INIT}" ]]; then
  # shellcheck source=/raid/home/than/CONDA_INIT.sh
  set +u
  source "${CONDA_INIT}"
  set -u
fi

if command -v mamba >/dev/null 2>&1; then
  CONDA_FRONTEND=mamba
else
  CONDA_FRONTEND=conda
fi

if ! conda env list | awk '{print $1}' | grep -Fxq "${VLA_CONDA_ENV}"; then
  "${CONDA_FRONTEND}" create -y -n "${VLA_CONDA_ENV}" "python=${PYTHON_VERSION}" pip
fi

set +u
conda activate "${VLA_CONDA_ENV}"
set -u
python -m pip install --upgrade pip wheel setuptools

if [[ "${INSTALL_TORCH}" == "1" ]]; then
  "${CONDA_FRONTEND}" install -y -c pytorch -c nvidia pytorch torchvision "${TORCH_CUDA_SPEC}"
fi

python -m pip install \
  numpy \
  pillow \
  imageio \
  imageio-ffmpeg \
  opencv-python \
  scipy \
  tqdm \
  transformers \
  accelerate \
  safetensors \
  open_clip_torch \
  einops

python - <<'PY'
import importlib

mods = ["numpy", "PIL", "imageio", "transformers", "torch", "open_clip"]
for mod in mods:
    importlib.import_module(mod)
print("vla-dinov2 environment is ready.")
PY

cat <<EOF

Environment created:
  ${VLA_CONDA_ENV}

Activate it with:
  source ${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh

RLBench/PyRep/CoppeliaSim are only needed for simulator rollout, not for
offline action-cache building, DINOv2 latent export, or policy training.
EOF
