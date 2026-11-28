# PiPER pick and place in MuJoCo

Depth-based perception, GraspNet grasp proposals, and joint position control for the six-joint PiPER arm. The application runs through a finite state machine and provides a MuJoCo viewer with head- and wrist-camera previews.

The checkout includes the GraspNet sources and checkpoint. Run host commands from the repository root, which contains `Dockerfile`, `solution.py`, and `docker/`.

## 1. Build the Docker image

The host needs Docker, an NVIDIA GPU with its driver and NVIDIA Container Toolkit, and an X11 or XWayland display for the viewer. The image installs Python 3.12, CUDA 12.1, PyTorch, MuJoCo, and the dependencies, and compiles the PointNet2 and KNN extensions.

**Host:**

```bash
docker build \
  --build-arg USER_UID="$(id -u)" \
  --build-arg USER_GID="$(id -g)" \
  -t mujoco_pick_place:latest .
```

Matching the host UID and GID lets the container user edit mounted files without changing their ownership. The first build downloads the dependencies and compiles the extensions, so it can take several minutes.

The equivalent helper command is:

```bash
./docker/build.sh
```

The image contains the runtime and compiled extensions; the application, scenes, and checkpoint are mounted from this checkout when the container starts. Rebuild after changing the Dockerfile or extension sources; Python source changes are available immediately through the mount.

## 2. Start the container

**Host:**

```bash
./docker/run.sh
```

The helper starts `mujoco_pick_place`, mounts this repository at `/home/dev/mujoco_ws/src/pick_and_place_mj`, and opens a shell in `/home/dev/mujoco_ws`. It forwards the display and Xauthority file when available, and enables GPU access when it detects the NVIDIA runtime.

Running `./docker/run.sh` from another host terminal opens an additional shell in the same running container.

## 3. Launch the simulation

From the **container's workspace directory**:

```bash
MUJOCO_GL=glfw python3 src/pick_and_place_mj/solution.py 1 0
```

Arguments are `level` and zero-based `scene` index:

| Level | Task |
| --- | --- |
| `1` | Stationary objects and a wide tray |
| `2` | Stationary objects and a narrow box |
| `3` | Objects arriving on a conveyor, with a tray |

Examples:

```bash
MUJOCO_GL=glfw python3 src/pick_and_place_mj/solution.py 2 0
MUJOCO_GL=glfw python3 src/pick_and_place_mj/solution.py 3 0
```

Without arguments, the program selects level `2`, scene `0`. Use `python3 src/pick_and_place_mj/solution.py --help` for the command-line syntax.

The FSM starts automatically; pressing Enter is not required. The viewer shows the scene, TCP axes, grasp overlays, and both camera previews, while the terminal reports state transitions and planning failures. Since this is a passive viewer, Python controls simulation stepping; the viewer's playback controls do not schedule the FSM.

Close the viewer or press **Ctrl+C in the terminal** to stop. During inference, shutdown is handled when control returns to the viewer callback. After the FSM finishes, the window remains open at the final pose until closed.

To launch directly from the **host** without opening a shell first:

```bash
./docker/run.sh env MUJOCO_GL=glfw \
  python3 src/pick_and_place_mj/solution.py 1 0
```

## Troubleshooting


### CUDA is unavailable

If the helper prints `No NVIDIA runtime`, configure NVIDIA Container Toolkit for Docker and recreate the container. GraspNet's custom operators require GPU access; installing CUDA Python packages inside the container does not enable GPU passthrough.

### KNN reports `Not compiled with GPU support`

The current KNN build script selects CUDA only when `torch.cuda.is_available()` is true during compilation. A normal Docker build may therefore produce a CPU-only KNN extension even with CUDA-enabled PyTorch installed. In a running GPU-enabled container, verify CUDA availability and rebuild KNN:

```bash
cd /home/dev/mujoco_ws/src/pick_and_place_mj
MAX_JOBS=2 python3 -m pip install --no-build-isolation --force-reinstall \
  ./GraspNet-PointNet2-Pytorch-General-Upgrade/knn
```

This repairs the running container; because the helper uses `--rm`, the package installation is lost when that container exits. A persistent fix requires the extension build configuration to select CUDA during image construction. An `invalid device function` or `no kernel image` error instead indicates an incompatible compiled GPU architecture; rebuild the extensions for the target GPU.

## Repository layout

```text
Dockerfile                  Container runtime and CUDA extension build
docker/build.sh             Build helper with host UID/GID mapping
docker/run.sh               Container, GPU, and display setup
solution.py                 FSM, perception, kinematics, control, and viewer entry
motion_estimation.py        Detection matching and planar velocity estimation
viewer_helpers.py           Camera panels and visualization overlays
env/                        Supplied MuJoCo cell and camera calibration
scenes/                     Example scenes for each level
GraspNet-PointNet2-Pytorch-General-Upgrade/
                            GraspNet sources, extensions, and checkpoint
report.tex                  Design report
```

The arm model comes from MuJoCo Menagerie (`env/assets/agilex_piper`, MIT license). Simulation dynamics and depth noise belong to this task setup and do not describe the real hardware.
