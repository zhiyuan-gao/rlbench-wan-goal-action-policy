#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
METHOD=gcvf BLOCK_INDEX="${BLOCK_INDEX:-13}" exec bash "${SCRIPT_DIR}/train_open_drawer_wan_block13_h3.sh"
