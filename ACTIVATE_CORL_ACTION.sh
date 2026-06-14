#!/usr/bin/env bash

# Shared activation hook for the VLA/action-policy scripts.
# Override VLA_CONDA_ENV if you want to use a differently named environment.

set -euo pipefail

if [[ "${SKIP_CONDA_ACTIVATE:-0}" == "1" ]]; then
  return 0 2>/dev/null || exit 0
fi

CONDA_INIT="${CONDA_INIT:-/raid/home/than/CONDA_INIT.sh}"
VLA_CONDA_ENV="${VLA_CONDA_ENV:-vla-dinov2}"

# The MKL activation hook expands these variables without defaults.
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-}"
export CONDA_MKL_INTERFACE_LAYER_BACKUP="${CONDA_MKL_INTERFACE_LAYER_BACKUP:-}"

if [[ -f "${CONDA_INIT}" ]]; then
  # shellcheck source=/raid/home/than/CONDA_INIT.sh
  set +u
  source "${CONDA_INIT}"
  set -u
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found. Source /raid/home/than/CONDA_INIT.sh or set SKIP_CONDA_ACTIVATE=1." >&2
  return 1 2>/dev/null || exit 1
fi

if conda env list | awk '{print $1}' | grep -Fxq "${VLA_CONDA_ENV}"; then
  set +u
  conda activate "${VLA_CONDA_ENV}"
  set -u
else
  echo "Conda env '${VLA_CONDA_ENV}' does not exist yet." >&2
  echo "Create it with: bash scripts/create_vla_dinov2_env.sh" >&2
  return 1 2>/dev/null || exit 1
fi
