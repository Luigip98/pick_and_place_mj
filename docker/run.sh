#!/usr/bin/env bash
# Start an interactive container (non-root, this package mounted, GPU/X11 if available).
# Run it again from another terminal to open a second shell in the same container.
# Usage: ./docker/run.sh [command...]     (default: bash)
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-mujoco_pick_place:latest}"
NAME="${NAME:-mujoco_pick_place}"
CONTAINER_HOME=/home/dev

# Already running -> attach a new shell
if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "Attaching to running container $NAME"
  exec docker exec -it "$NAME" "${@:-bash}"
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Image $IMAGE not found, run $PKG_DIR/docker/build.sh first" >&2
  exit 1
fi

ARGS=(
  --rm -it
  --name "$NAME"
  --hostname "$NAME"
  # The package only (it has its own git repo), at the path it had in the workspace,
  # so commands run from ~/mujoco_ws keep working: python3 src/pick_and_place_mj/...
  -v "$PKG_DIR":"$CONTAINER_HOME/mujoco_ws/src/pick_and_place_mj"
)

# GPU: only if the NVIDIA container runtime is installed, otherwise CPU (EGL/Mesa)
if docker info 2>/dev/null | grep -qi 'runtimes:.*nvidia'; then
  echo "NVIDIA runtime found: enabling GPU"
  ARGS+=(--gpus all)
else
  echo "No NVIDIA runtime: running on CPU"
fi

# X11: for the MuJoCo viewer window (MUJOCO_GL=glfw)
if [ -n "${DISPLAY:-}" ] && [ -d /tmp/.X11-unix ]; then
  ARGS+=(-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
  XAUTH_FILE="${XAUTHORITY:-$HOME/.Xauthority}"
  if [ -f "$XAUTH_FILE" ]; then
    ARGS+=(-e XAUTHORITY="$CONTAINER_HOME/.Xauthority"
           -v "$XAUTH_FILE":"$CONTAINER_HOME/.Xauthority:ro")
  fi
fi

# Mesa hardware acceleration (Intel/AMD)
[ -e /dev/dri ] && ARGS+=(--device /dev/dri)

exec docker run "${ARGS[@]}" "$IMAGE" "${@:-bash}"
