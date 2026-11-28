#!/usr/bin/env bash
# Build the image with a non-root user matching the current host user.
# Usage: ./docker/build.sh [extra docker build args...]
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-mujoco_pick_place:latest}"
echo "Building docker image for pick_and_place_mj in $PKG_DIR"

docker build \
  -t "$IMAGE" \
  --build-arg USER_UID="$(id -u)" \
  --build-arg USER_GID="$(id -g)" \
  -f "$PKG_DIR/Dockerfile" \
  "$@" \
  "$PKG_DIR"

echo "Built $IMAGE. Start it with: $PKG_DIR/docker/run.sh"
