#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for action_format in mole_delta_rpy7 absolute_rpy7; do
  ACTION_FORMAT="${action_format}" \
  bash "${SCRIPT_DIR}/run_current_obs_rpy_diffusion.sh"
done
