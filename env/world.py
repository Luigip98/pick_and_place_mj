"""The MuJoCo model of a scene: the PiPER with its gripper, a D435 on the wrist and an egocentric one, a table, a
container, some objects and, at level 3, a conveyor."""
import os
import pathlib

import mujoco
import numpy as np

ROBOT = pathlib.Path(__file__).parent / "assets" / "agilex_piper" / "piper.xml"
HOME = [0.0, 1.2, -1.3, 0.0, 1.0, 0.0]
WALL = 0.005
DEPTH = (848, 480, 58.0)                      # width, height, vertical field of view (deg)
COLOR = (848, 480, 42.0)
# Where the cameras are mounted (do not modify): m, "wrist" in link6's frame, "head" in the base's. A camera stands at `position`
# and looks at `target`; `up` is the direction that is up in its image.
CAMERAS = pathlib.Path(__file__).parent / "cameras.json"
G = mujoco.mjtGeom


def _quat(yaw):
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def _mount(body, c):
    """Places a camera's body: its frame is the optical one (x right, y down, z forward)."""
    z = np.subtract(c["target"], c["position"]).astype(float)
    x = np.cross(z, c["up"])
    z, x = z / np.linalg.norm(z), x / np.linalg.norm(x)
    body.pos = c["position"]
    body.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    body.alt.xyaxes = [*x, *np.cross(z, x)]


def build(scene, cameras) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(os.fspath(ROBOT))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.map.znear, spec.visual.map.zfar = 0.005, 20.0
    spec.stat.extent = 1.0
    w, tz = spec.worldbody, scene["table_z"]
    w.add_light(pos=[0, 0, 2], dir=[0, 0, -1])
    table = w.add_body(name="table", pos=[0.3, 0, tz - 0.015])
    table.add_geom(name="table", type=G.mjGEOM_BOX, size=[0.5, 0.7, 0.015], rgba=[.8, .75, .7, 1])
    for b in ("base_link", "link1"):
        spec.add_exclude(bodyname1="table", bodyname2=b)

    c = scene["container"]
    half, h, rgba = c["side"] / 2, c["height"], [.25, .35, .6, 1]
    container = w.add_body(name="container", pos=[c["x"], c["y"], tz], quat=_quat(c["yaw"]))
    container.add_geom(type=G.mjGEOM_BOX, size=[half, half, WALL / 2], pos=[0, 0, WALL / 2], rgba=rgba)
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        size = [WALL / 2, half + WALL, h / 2] if sx else [half + WALL, WALL / 2, h / 2]
        o = half + WALL / 2
        container.add_geom(type=G.mjGEOM_BOX, size=size, pos=[sx * o, sy * o, h / 2], rgba=rgba)

    top = tz
    if "belt" in scene:             # along y; its surface moves towards -y and takes along what stands on it
        b = scene["belt"]
        y0, y1, hw, hh = b["y_end"], b["y_start"], b["width"] / 2, b["height"] / 2
        top = tz + b["height"]
        belt = w.add_body(name="belt", pos=[b["x"], (y0 + y1) / 2, tz + hh])
        belt.add_geom(name="belt", type=G.mjGEOM_BOX, size=[hw, (y1 - y0) / 2, hh], rgba=[.2, .2, .22, 1],
                      surfacevel=[0, -b["speed"], 0, 0, 0, 0])
        for s in (-1, 1):
            belt.add_geom(type=G.mjGEOM_BOX, size=[.005, (y1 - y0) / 2, hh], pos=[s * (hw + .005), 0, 0],
                          rgba=[.65, .65, .68, 1])

    for i, o in enumerate(scene["objects"]):
        body = w.add_body(name=f"object{i}", pos=[o["x"], o["y"], top + 0.001], quat=_quat(o["yaw"]))
        body.add_freejoint(name=f"object{i}")
        r, H, mass = o["r"], o["h"], o["mass"]
        kw = dict(friction=[0.9, 0.01, 0.001], condim=6, solref=[0.004, 1], solimp=[.95, .99, .001, .5, 2], rgba=[*o["color"], 1])
        if o["type"] == "bottle":
            body.add_geom(type=G.mjGEOM_CYLINDER, size=[r, H * .39, 0], pos=[0, 0, H * .39], mass=mass * .85, **kw)
            body.add_geom(type=G.mjGEOM_CYLINDER, size=[.014, H * .11, 0], pos=[0, 0, H * .89], mass=mass * .15, **kw)
        elif o["type"] == "ball":
            body.add_geom(type=G.mjGEOM_SPHERE, size=[r, 0, 0], pos=[0, 0, r], mass=mass, **kw)
        elif o["type"] == "block":
            body.add_geom(type=G.mjGEOM_BOX, size=[r, o["r2"], H / 2], pos=[0, 0, H / 2], mass=mass, **kw)
        elif o["type"] == "cup":
            n, t = 20, 0.006                     # thinner walls let the fingers through
            body.add_geom(type=G.mjGEOM_CYLINDER, size=[r, t / 2, 0], pos=[0, 0, t / 2], mass=mass * .3, **kw)
            rm = r - t / 2
            for k in range(n):
                a = 2 * np.pi * k / n
                body.add_geom(type=G.mjGEOM_BOX, size=[t / 2, rm * np.tan(np.pi / n), (H - t) / 2],
                              pos=[rm * np.cos(a), rm * np.sin(a), (H + t) / 2], quat=_quat(a), mass=mass * .7 / n,
                              **kw)
        else:
            raise ValueError(o["type"])

    cam = spec.body("link6").add_body(name="d435", gravcomp=1)
    _mount(cam, cameras["wrist"])
    cam.add_geom(type=G.mjGEOM_BOX, size=[.045, .0125, .0125], pos=[0, 0, -.014], mass=.072, rgba=[.6, .6, .6, 1])
    head = w.add_body(name="head")
    _mount(head, cameras["head"])
    for body, prefix in ((cam, "wrist"), (head, "head")):
        for name, c in (("depth", DEPTH), ("color", COLOR)):
            body.add_camera(name=f"{prefix}_{name}", quat=[0, 1, 0, 0], fovy=c[2])
    for f in ("link7", "link8"):
        for g in spec.body(f).geoms:
            if g.type == G.mjGEOM_BOX:
                g.condim, g.friction = 6, [1.0, 0.01, 0.001]
    # A stiffer position loop than the Menagerie's
    for name, kp, kv in (("joint1", 600, 30), ("joint2", 600, 30), ("joint3", 600, 30), ("joint4", 300, 10),
                         ("joint5", 200, 6), ("joint6", 100, 3), ("gripper", 600, 30)):
        a = spec.actuator(name)
        a.gainprm[0], a.biasprm[1], a.biasprm[2] = kp, -kp, -kv
    for e in spec.equalities:                     # the two fingers move together, as geared
        e.solref, e.solimp = [0.004, 1], [.99, .999, .0001, .5, 2]
    for j in ("joint7", "joint8"):
        spec.joint(j).damping[0] = 5.0
    spec.option.timestep = 0.002
    return spec.compile()
