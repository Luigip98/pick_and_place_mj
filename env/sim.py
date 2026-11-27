"""The simulated cell. `sim.model` and `sim.data` are MuJoCo's own; advance the time only with `sim.step()`."""
import json
import pathlib

import mujoco
import numpy as np
from scipy import ndimage

from . import world

MIN_RANGE, MAX_RANGE, BASELINE = 0.195, 3.0, 0.050   # m, D435


class OutOfTime(Exception):
    """The scene's simulated time is over."""


class Sim:
    def __init__(self, scene):
        self.model = world.build(scene, json.loads(world.CAMERAS.read_text()))
        self.data = mujoco.MjData(self.model)
        self.time_limit = scene["time_limit"]                 # s, simulated
        self._rng = np.random.default_rng(scene.get("seed", 0))
        self._renderers = {}
        q = [self.model.joint(f"joint{i}").qposadr[0] for i in range(1, 7)]
        self.data.qpos[q] = world.HOME
        self.data.ctrl[:6] = world.HOME
        for n, v in (("joint7", .035), ("joint8", -.035)):
            self.data.qpos[self.model.joint(n).qposadr[0]] = v
        self.data.ctrl[6] = .035
        for _ in range(250):
            mujoco.mj_step(self.model, self.data)
        self._t0 = self.data.time

    @property
    def time(self):
        """s, since the start of the scene."""
        return self.data.time - self._t0

    def step(self, n=1):
        """Advances by n steps of 2 ms. The controls are in `sim.data.ctrl`: the six joints' positions (rad), then
        half of the gripper's opening (m, 0 to 0.035)."""
        for _ in range(n):
            if self.time >= self.time_limit:
                raise OutOfTime
            self._advance()

    def _advance(self):
        mujoco.mj_step(self.model, self.data)

    def intrinsics(self, stream="depth"):
        """Of a stream, "depth" or "color": the two cameras are equal."""
        w, h, fovy = world.DEPTH if stream == "depth" else world.COLOR
        f = h / 2 / np.tan(np.deg2rad(fovy) / 2)
        return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])

    def depth(self, camera="wrist"):
        """A D435's depth image, m, 480x848; 0 = no measurement. Cameras: "wrist" (on the arm), "head" (egocentric)."""
        z = self._render(f"{camera}_depth").astype(float)
        fb, rng = self.intrinsics()[0, 0] * BASELINE, self._rng
        n = ndimage.gaussian_filter(rng.standard_normal(z.shape), 1.5)
        out = fb / np.maximum(fb / z + n * 0.08 / n.std(), 1e-3)
        edge = (ndimage.maximum_filter(z, 5) - ndimage.minimum_filter(z, 5)) > 0.02
        blob = ndimage.gaussian_filter(rng.standard_normal(z.shape), 4)
        blob /= blob.std()
        out[(edge & (blob > 0)) | (blob > 3.2) | (z < MIN_RANGE) | (z > MAX_RANGE)] = 0
        return np.round(out, 3).astype(np.float32)

    def color(self, camera="wrist"):
        """A D435's colour image, uint8, 480x848x3 (its field of view is narrower than the depth's)."""
        return self._render(f"{camera}_color")

    def _render(self, camera):
        if camera not in self._renderers:
            w, h, _ = world.DEPTH if camera.endswith("depth") else world.COLOR
            self._renderers[camera] = mujoco.Renderer(self.model, h, w)
            if camera.endswith("depth"):
                self._renderers[camera].enable_depth_rendering()
        r = self._renderers[camera]
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}


def load_scenes(level):
    return json.loads((pathlib.Path(__file__).parent.parent / "scenes" / f"level{level}.json").read_text())
