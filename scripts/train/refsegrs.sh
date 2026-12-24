#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../common.sh"
NUM_GPUS="${1:-4}"
if (($#)); then shift; fi
exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" \
  tools/train.py --config configs/evisam3/refsegrs-evf-sam3.yaml \
  --name refsegrs_evfsam3 "$@"
