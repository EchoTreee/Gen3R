#!/bin/bash
# Stage 2: 49f ckpt-8000 clean validation proxy. train_dit_iggt.py has no validate_only mode,
# so this runs the same one-step sanity path used as the preflight validation.
set -euo pipefail
bash experiments/iggt-integration-verify/run_stage2_49f_ckpt8000_preflight.sh \
  2>&1 | tee experiments/iggt-integration-verify/logs/stage2_49f_ckpt8000_validation_clean.log
