#!/usr/bin/env bash
# Build the code in this checkout and run run specs one after another against S3.
# Called by the EC2 user data after it unpacked the code; the container test calls it too.
# PIPELINE_ARGS goes to every scripts/run_pipeline.py call (e.g. "--remote scvi_fit").
# On a machine with an NVIDIA GPU torch is swapped for the CUDA build of the locked version.
# Usage: bash infra/aws/run_on_host.sh <s3://bucket/prefix> <work dir> <run name>...
set -euo pipefail
S3_BASE=$1
WORK=$2
shift 2
cd "$(dirname "$0")/../.."

echo "== build $(date -u +%FT%TZ)"
make bonsai
# scvi group only: the scout group needs private viewer checkouts the pipeline never imports
uv sync --frozen --no-default-groups --group scvi
if nvidia-smi -L >/dev/null 2>&1; then
  # the lock pins the CPU wheel; PyPI's Linux wheel of the same version is the CUDA build
  TORCH=$(.venv/bin/python -c "import importlib.metadata as m; print(m.version('torch').split('+')[0])")
  uv pip install --python .venv/bin/python --reinstall-package torch --index-url https://pypi.org/simple "torch==$TORCH"
  .venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('GPU:', torch.cuda.get_device_name(0))"
fi

for RUN in "$@"; do
  echo "== pipeline $RUN $(date -u +%FT%TZ)"
  # shellcheck disable=SC2086  # PIPELINE_ARGS holds several arguments
  .venv/bin/python scripts/run_pipeline.py "infra/runs/$RUN.toml" \
    --s3 "$S3_BASE" --work-dir "$WORK" --threads "$(nproc)" ${PIPELINE_ARGS:-}
done
