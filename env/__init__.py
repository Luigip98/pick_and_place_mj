import os

os.environ.setdefault("MUJOCO_GL", "egl")     # as in the check of part 1: no display is needed

from .sim import OutOfTime, Sim, load_scenes  # noqa: E402, F401
