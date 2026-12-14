#!/usr/bin/env bash
# System packages, AWS CLI v2 and uv for a pipeline host on Ubuntu 24.04. The EC2 user data
# runs it before the code is downloaded; infra/aws/test/Dockerfile runs it too, so the local
# container test builds on the same packages.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# boot-time apt jobs (unattended-upgrades) can hold the dpkg lock for minutes
APT=(apt-get -o DPkg::Lock::Timeout=900)
"${APT[@]}" update -q
# build-essential: gcc/g++ with libstdc++.a for pybonsai's static libstdc++;
# libeigen3-dev: Eigen 3.4 for the Bonsai build; git: cmake fetches nlopt
"${APT[@]}" install -y -q --no-install-recommends \
  build-essential cmake ninja-build libeigen3-dev zlib1g-dev git curl unzip ca-certificates procps

if ! command -v aws >/dev/null; then
  curl -sSL "https://awscli.amazonaws.com/awscli-exe-linux-$(uname -m).zip" -o /tmp/awscli.zip
  unzip -q /tmp/awscli.zip -d /tmp
  /tmp/aws/install
  rm -rf /tmp/aws /tmp/awscli.zip
fi
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
fi
