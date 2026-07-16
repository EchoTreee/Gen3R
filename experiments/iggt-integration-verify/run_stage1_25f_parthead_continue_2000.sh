#!/bin/bash
# Compatibility wrapper for the 21f PartHead-supervised 2000-step Stage 1 continuation.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$SCRIPT_DIR/run_stage1_25f_continue_2000.sh"
