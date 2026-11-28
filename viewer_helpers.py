"""Camera panels and decorative MuJoCo overlays, independent of task control.

Draw the background before overlays: it resets the decorative scene geometry count.
Projection and task dimensions are supplied by the caller to avoid circular imports.
"""

import mujoco
import numpy as np
from PIL import Image, ImageDraw


def camera_panel(rgb, title, size):
    """Resize an RGB image and add a readable camera label."""
    image = Image.fromarray(rgb)
    image.thumbnail((size[0], max(1, size[1] - 24)))
    panel = Image.new("RGB", (image.width, image.height + 24), "black")
    panel.paste(image, (0, 24))
    ImageDraw.Draw(panel).text((6, 5), title, fill="white")
    return np.asarray(panel)


def annotate_head(rgb, state, project, *, finger_reach):
    """Red pins on the objects' tops and the container's corners; orange dots where the depth map
    sees something standing in the container; yellow: the planned release footprint."""
    container = state.get("container")
    if container is None:
        return rgb
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    pins = [np.array([*item["center"], state["table_z"] + item["height"]]) for item in state.get("objects", [])]
    pins += list(container["opening_corners_world"])
    for u, v in project(np.array(pins)):
        draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill="red", outline="white")
    occupied = np.asarray(state.get("occupied", np.empty((0, 2)))).reshape(-1, 2)[::4]   # every 4th square
    if len(occupied):
        squares = np.c_[occupied, np.full(len(occupied), container["floor_z"])]
        for u, v in project(squares):
            draw.ellipse((u - 1.5, v - 1.5, u + 1.5, v + 1.5), fill="orange")
    landing = np.asarray(state.get("landing", np.empty((0, 2)))).reshape(-1, 2)
    if len(landing):
        # Green: the area the held object may cover once released (any free spot's whole footprint).
        spots = np.c_[landing, np.full(len(landing), container["floor_z"])]
        for u, v in project(spots):
            draw.ellipse((u - 1, v - 1, u + 1, v + 1), fill="lime")
    release = state.get("release")
    if release is not None:
        # Yellow: where the held object's footprint will stand once released.
        corners = [tuple(point) for point in project(release)]
        draw.polygon(corners, outline="yellow", width=2)
    grasp = state.get("grasp")
    if grasp is not None:
        # Green: the two fingertips of the chosen GraspNet grasp, joined by the closing line.
        T = grasp["T"]
        tips = T[:3, 3] + finger_reach * T[:3, 2] + np.outer([-0.5, 0.5], grasp["width"] * T[:3, 1])
        (u0, v0), (u1, v1) = project(tips)
        draw.line((u0, v0, u1, v1), fill="lime", width=2)
        for u, v in ((u0, v0), (u1, v1)):
            draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill="lime")
    return np.asarray(image)


def draw_tcp_frame(viewer, kin, length=0.05):
    T_world_tcp = kin["T_world_tcp"]
    position = T_world_tcp[:3, 3]
    rotation = T_world_tcp[:3, :3]
    colors = ((1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1))   # X red, Y green, Z blue

    with viewer.lock():
        scene = viewer.user_scn

        for axis, color in enumerate(colors):
            geom = scene.geoms[scene.ngeom]

            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW,
                               np.zeros(3), np.zeros(3), np.eye(3).ravel(), color)
            mujoco.mjv_connector(
                geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.002,
                position, position + length * rotation[:, axis],
            )

            geom.emission = 1
            geom.castshadow = False
            scene.ngeom += 1


def gripper_segments(grasp):
    """GraspNet's gripper outline, as graspnetAPI draws it: two fingers, the palm, the approach tail.

    In the grasp frame x is the approach and y the closing direction; the fingertips are
    `depth` beyond the center and the palm 20 mm behind it.
    """
    R, center = grasp["rotation"], grasp["center"]
    half, depth, palm, tail = grasp["width"] / 2, grasp["depth"], 0.02, 0.04

    def point(x, y):
        return center + R @ np.array([x, y, 0.0])

    return [
        (point(-palm, -half), point(depth, -half)),   # finger
        (point(-palm, half), point(depth, half)),     # finger
        (point(-palm, -half), point(-palm, half)),    # palm
        (point(-palm - tail, 0.0), point(-palm, 0.0)),   # tail, pointing back along the approach
    ]


def draw_grasps(viewer, state, cache, limit):
    """Top-down candidates in the 3D viewer: red (low rank) to green (high); the chosen one thick and blue.

    Call right after the background, which leaves one geom. The viewer is refreshed every
    simulation step, so the capsules are rebuilt only when the grasps change; otherwise the
    geoms already written in user_scn are reused, by extending ngeom over them.
    """
    grasps = (state.get("grasps") or [])[:limit]
    chosen = (state.get("grasp") or {}).get("graspnet")
    key = (id(state.get("grasps")), len(grasps), id(chosen))
    with viewer.lock():
        scene = viewer.user_scn
        if key == cache.get("key"):
            scene.ngeom += cache["count"]
            return
        first = scene.ngeom
        scores = np.array([grasp.get("rank", grasp["score"]) for grasp in grasps])
        low, span = (scores.min(), np.ptp(scores) + 1e-9) if len(scores) else (0.0, 1.0)
        items = [(grasp, (1 - (score - low) / span, (score - low) / span, 0.0, 0.9), 0.0012)
                 for grasp, score in zip(grasps, scores)]
        if chosen is not None:
            items.append((chosen, (0.1, 0.4, 1.0, 1.0), 0.003))
        for grasp, rgba, radius in items:
            for start, end in gripper_segments(grasp):
                if scene.ngeom >= scene.maxgeom:
                    break
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                    np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(rgba, float))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, start, end)
                geom.emission = 0.6
                geom.castshadow = False
                scene.ngeom += 1
        cache.update(key=key, count=scene.ngeom - first)


def draw_release(viewer, state, cache, *, map_step, place_step):
    """The release decision in the 3D viewer, at the container floor: green, the area the held
    object may cover once released (any free spot's whole footprint); red squares where the depth
    map sees something standing;
    the chosen footprint outlined in yellow. Kept until the next pick, to compare with where the
    object really landed. Rebuilt only when it changes, like draw_grasps."""
    container = state.get("container")
    if container is None:
        return
    landing = np.asarray(state.get("landing", np.empty((0, 2)))).reshape(-1, 2)
    occupied = np.asarray(state.get("occupied", np.empty((0, 2)))).reshape(-1, 2)
    release = state.get("release")
    with viewer.lock():
        scene = viewer.user_scn
        key = (id(state.get("landing")), id(state.get("occupied")), id(release), scene.ngeom)
        if key == cache.get("key"):
            scene.ngeom += cache["count"]
            return
        first, floor = scene.ngeom, container["floor_z"]

        def add(kind, size, position, rgba):
            if scene.ngeom < scene.maxgeom:
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, kind, np.asarray(size, float), np.asarray(position, float),
                                    np.eye(3).ravel(), np.asarray(rgba, float))
                geom.emission, geom.castshadow = 0.8, False
                scene.ngeom += 1

        for x, y in occupied[::2]:
            add(mujoco.mjtGeom.mjGEOM_BOX, [map_step / 2, map_step / 2, 0.001], [x, y, floor + 0.002], (0.9, 0.1, 0.1, 0.8))
        for x, y in landing:   # flat squares, filling the area
            add(mujoco.mjtGeom.mjGEOM_BOX, [place_step / 4, place_step / 4, 0.0005], [x, y, floor + 0.003],
                (0.1, 0.9, 0.2, 0.6))
        if release is not None:
            corners = np.asarray(release)
            for start, end in zip(corners, np.roll(corners, -1, axis=0)):
                if scene.ngeom < scene.maxgeom:
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                        np.eye(3).ravel(), np.array([1.0, 0.9, 0.0, 1.0]))
                    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.002,
                                         start + [0, 0, 0.006], end + [0, 0, 0.006])
                    geom.emission, geom.castshadow = 0.8, False
                    scene.ngeom += 1
        cache.update(key=(key[0], key[1], key[2], first), count=scene.ngeom - first)


def draw_background(sim, viewer):
    """Draw a white backdrop in the viewer without changing the task model."""
    with viewer.lock():
        scene = viewer.user_scn
        mujoco.mjv_updateCamera(sim.model, sim.data, viewer.cam, scene)
        camera = scene.camera[0]
        forward = np.array(camera.forward, dtype=float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, camera.up)
        right /= np.linalg.norm(right)
        up = np.cross(-forward, right)
        distance = 0.95 * camera.frustum_far

        background = scene.geoms[0]
        mujoco.mjv_initGeom(
            background,
            mujoco.mjtGeom.mjGEOM_PLANE,
            size=[10 * distance, 10 * distance, 0.1],
            pos=camera.pos + distance * forward,
            mat=np.column_stack((right, up, -forward)).ravel(),
            rgba=[1, 1, 1, 1],
        )
        background.emission = 1
        background.specular = 0
        background.castshadow = False
        scene.ngeom = 1
