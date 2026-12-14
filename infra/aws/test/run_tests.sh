#!/usr/bin/env bash
# Local test of infra/aws against aws-emulator, no AWS account or charges involved:
#   1. start aws-emulator (Docker) on 127.0.0.1:$PORT
#   2. terraform apply in the "emulator" workspace, then check a second plan is empty
#   3. upload the run's inputs and the code tarball with scripts/aws_runs.py
#   4. launch --dry-run and launch (the emulator records the instance but runs no user data)
#   5. run the user data's steps (unpack code from S3, run_on_host.sh) in an Ubuntu 24.04
#      container, then again in a fresh container, where every stage must be skipped
#      because its marker is in S3
# Usage: bash infra/aws/test/run_tests.sh [run name]   (from the repo root)
set -euo pipefail

# ---- options ----------------------------------------------------------------
RUN=${1:-test_tiny}                       # infra/runs/<RUN>.toml
PORT=9297
EMULATOR_IMAGE=bonsai-loop-aws-emulator
EMULATOR_CONTAINER=bonsai-loop-aws-emulator
HOST_IMAGE=bonsai-loop-host
UV_CACHE_VOLUME=bonsai-loop-uv-cache      # keeps wheels between test runs
LOG_DIR=data/pipeline_test/aws_emulator   # container logs
# ------------------------------------------------------------------------------

cd "$(dirname "$0")/../../.."
mkdir -p "$LOG_DIR" "$HOME/.aws/emulator"
EMU_DIR="$HOME/.aws/emulator/$PORT"

echo "== 1. aws-emulator"
docker build -q -t "$EMULATOR_IMAGE" -f infra/aws/test/emulator.Dockerfile infra/aws/test >/dev/null
if ! curl -sf --cacert "$EMU_DIR/ca.pem" "https://127.0.0.1:$PORT/__admin/health" >/dev/null 2>&1; then
  docker rm -f "$EMULATOR_CONTAINER" >/dev/null 2>&1 || true
  docker run -d --name "$EMULATOR_CONTAINER" --memory=2g --memory-swap=2g \
    --user "$(id -u):$(id -g)" -p "127.0.0.1:$PORT:$PORT" \
    -e HOME="$HOME" -v "$HOME/.aws/emulator:$HOME/.aws/emulator" \
    "$EMULATOR_IMAGE" -p "$PORT" --telemetry off >/dev/null
  for _ in $(seq 30); do
    curl -sf --cacert "$EMU_DIR/ca.pem" "https://127.0.0.1:$PORT/__admin/health" >/dev/null 2>&1 && break
    sleep 1
  done
fi
# shellcheck source=emulator.env
source infra/aws/test/emulator.env
aws sts get-caller-identity --query Arn --output text

echo "== 2. terraform"
# the real bucket exists already and Terraform only reads it; make it in the emulator
BUCKET=$(sed -n '/variable "bucket_name"/,/}/s/.*default *= *"\(.*\)"/\1/p' infra/aws/variables.tf)
aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null || aws s3 mb "s3://$BUCKET" >/dev/null
TF_VARS=(-var "endpoint=https://127.0.0.1:$PORT" -var region=us-east-1)
env -u TF_WORKSPACE terraform -chdir=infra/aws init -input=false >/dev/null
env -u TF_WORKSPACE terraform -chdir=infra/aws workspace select -or-create emulator >/dev/null
terraform -chdir=infra/aws apply -auto-approve -input=false "${TF_VARS[@]}" | tail -1
terraform -chdir=infra/aws plan -detailed-exitcode -input=false "${TF_VARS[@]}" >/dev/null \
  || { echo "second plan is not empty"; exit 1; }
S3_BASE=$(terraform -chdir=infra/aws output -raw s3_base)

echo "== 3. inputs and code"
aws s3 rm "$S3_BASE/runs/$RUN" --recursive --only-show-errors
uv run --no-sync python scripts/aws_runs.py upload-inputs "infra/runs/$RUN.toml"
CODE=$(uv run --no-sync python scripts/aws_runs.py package | tee /dev/stderr | sed -n 's#^code: .*/\(code/[^ ]*\) (.*#\1#p')

echo "== 4. launch"
uv run --no-sync python scripts/aws_runs.py launch "infra/runs/$RUN.toml" --code "$CODE" --dry-run
uv run --no-sync python scripts/aws_runs.py launch "infra/runs/$RUN.toml" --code "$CODE" --spot

echo "== 5. host container"
docker build -q -t "$HOST_IMAGE" -f infra/aws/test/host.Dockerfile infra/aws >/dev/null
host() {
  # the user data's steps after install_system.sh; emulator credentials mounted read-only
  docker run --rm --network host \
    -v "$EMU_DIR:/emulator:ro" -v "$UV_CACHE_VOLUME:/root/.cache/uv" \
    -e AWS_ENDPOINT_URL -e AWS_EC2_METADATA_DISABLED -e AWS_DISABLE_HOST_PREFIX_INJECTION \
    -e AWS_REGION -e AWS_DEFAULT_REGION \
    -e AWS_SHARED_CREDENTIALS_FILE=/emulator/emulator_credentials \
    -e AWS_CONFIG_FILE=/emulator/config -e AWS_CA_BUNDLE=/emulator/ca.pem \
    "$HOST_IMAGE" bash -c "set -euo pipefail
      mkdir -p /opt/bonsai-loop
      aws s3 cp $S3_BASE/$CODE - | tar xz -C /opt/bonsai-loop
      bash /opt/bonsai-loop/infra/aws/run_on_host.sh $RUN $S3_BASE /opt/work"
}
host 2>&1 | tee "$LOG_DIR/$RUN.first.log" | grep -E '^(==|=====)|finished in|done, skipping|Error|error:' || true
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "first container failed: $LOG_DIR/$RUN.first.log"; exit 1; }
host 2>&1 | tee "$LOG_DIR/$RUN.resume.log" | grep -E 'done, skipping|finished in' || true
if grep -q 'finished in' "$LOG_DIR/$RUN.resume.log"; then
  echo "resume reran a finished stage: $LOG_DIR/$RUN.resume.log"
  exit 1
fi

echo "== results in $S3_BASE/runs/$RUN"
aws s3 ls "$S3_BASE/runs/$RUN/" | head -20
aws s3 ls "$S3_BASE/runs/$RUN/markers/"
echo "all infra tests passed"
