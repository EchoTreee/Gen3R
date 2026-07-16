#!/bin/bash
# Compatibility wrapper for the 21f PartHead Stage 1 task.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$SCRIPT_DIR/run_stage1_25f_parthead_feasibility.sh"
