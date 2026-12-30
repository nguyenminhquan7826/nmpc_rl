#!/usr/bin/env bash
# Offline only. Stop existing runners before updating the deployment.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 tools/restore_v11.py --apply
bash tools/check_hse2.sh --pty
