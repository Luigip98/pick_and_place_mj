from __future__ import annotations

from env import OutOfTime, Sim, load_scenes
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import viewer_helpers
from motion_estimation import BeltVelocityEstimator, MOTION_NOISE_SPEED, MOTION_SAMPLE_INTERVAL, predict_xy

from dataclasses import dataclass, field
from copy import deepcopy
from enum import Enum, auto
from types import SimpleNamespace
import argparse
import contextlib
import io
import os
import signal
import sys
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np


TCP_OFFSET = np.array([0.0, 0.0, 0.10503])   # link6 -> TCP, between the finger pads
FINGER_REACH = 0.03          # m, the fingertips end this far beyond the TCP along its z axis
MAX_OPENING = 0.07           # m, full aperture of the gripper
BASE_RADIUS = 0.10           # m, depth points closer than this to the base axis are the robot
JOINT_SPEED = np.array([1.5, 1.5, 1.5, 3.0, 3.0, 3.0])   # rad/s, peak joint speed of a move
CYCLE_TIME = 12.0            # s, simulated time needed for one more pick and place
PICK_OPEN_TIME = 0.3         # s, shared by interception timing and gripper execution
PICK_CLOSE_TIME = 0.4
PICK_SETTLE_TIME = 0.2
PREGRASP_DISTANCE = 0.08     # m downstream for moving grasps from above; otherwise back along approach
PREGRASP_FROM_ABOVE_COS = np.cos(np.deg2rad(30))   # within 30 deg of world down
INTERCEPT_HORIZON = 8.0      # s: longest wait at the pre-grasp waypoint for a moving object to come in reach
INTERCEPT_STEP = 0.5         # s between the waits tried, earliest closure first
PICK_REACH = 0.60            # m from the base axis: interception points farther out are skipped without IK
INSPECTION_AZIMUTHS = np.deg2rad([-90 ,-60, -30, 0, 30, 60, 90])   # right to left
VIEW_TARGET_RADII = (0.38, 0.65)   # m from the base axis: at each azimuth the wrist looks near, then far
VIEW_HEIGHT = 0.36           # m above the table: wrist camera position while inspecting (0.40 cannot look as near)
VIEW_CAMERA_RADIUS = 0.15    # m from the base axis: the arm stays back (closer is unreachable at +-60 deg)
# Table points the wrist camera looks at, in a serpentine scan of the table plane:
# right near -> right far -> next far -> next near -> ... so that consecutive views are close.
INSPECTION_TARGETS = [
    radius * np.array([np.cos(azimuth), np.sin(azimuth)])
    for index, azimuth in enumerate(INSPECTION_AZIMUTHS)
    for radius in (VIEW_TARGET_RADII if index % 2 == 0 else VIEW_TARGET_RADII[::-1])
]
VIEW_ROLLS = np.deg2rad([0, 60, -60, 120, -120, 180])   # image rolls tried by IK: depth does not care
MIN_CORNER_POINTS = 10       # wall voxels needed near each corner: seen corners have 60+, hidden ones 0-1
CONTAINER_MASK_MARGIN = 0.01   # m, GraspNet gets no points this close to the container's outer walls
CONTAINER_AGREE_DISTANCE = 0.02     # m: head and wrist fits must agree on center and side lengths
CONTAINER_AGREE_YAW = np.deg2rad(5)  # and on the yaw
CONTAINER_VOXEL = 0.004      # m: the views accumulated to fit the container are thinned to this grid
MIN_CORNERS_PER_CAMERA = 3   # enough for a single-camera fit; agreeing cameras together cover all four
CONTAINER_CONFIRMATION_TIMEOUT = 10.0   # simulation seconds to wait after the first complete fit
MAP_STEP = 0.005             # m: squares of the container's occupancy map, measured from depth
MAP_MIN_POINTS = 3           # depth points a square needs to count as occupied (single points are noise)
STANDING_HEIGHT = 0.02       # m above the container floor: depth points this high are something standing
PLACE_MARGIN = 0.012          # m: gap kept between a released object's footprint and other objects
                             # (measured release errors: 5-25 mm)
WALL_MARGIN = 0.012           # m: gap kept between a released object's footprint and the walls
CELL_SIZE = 0.07             # m: release cells, laid out inside the opening minus WALL_MARGIN on each
                             # side: the tray (260 mm) gets 3 x 3, the box (150 mm) one in the middle
PLACE_STEP = 0.01            # m: with no free cell, release spots are searched every PLACE_STEP
RELEASE_TRIES = 12           # release spots tried with IK, best first

# GraspNet-1Billion baseline (PointNet2 upgrade). Override the paths with environment variables.
GRASPNET_ROOT = os.environ.get(   # default: the copy inside this package
    "GRASPNET_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "GraspNet-PointNet2-Pytorch-General-Upgrade"),
)
GRASPNET_CHECKPOINT = os.environ.get("GRASPNET_CHECKPOINT", os.path.join(GRASPNET_ROOT, "checkpoint-kn.tar"))
GRASPNET_POINTS = 20000      # points sampled from the cloud, as in training
GRASPNET_CROP = 0.10         # m, keep depth points within this XY distance of a perceived object
GRASPNET_TOP_K = 30          # candidates per target tried with IK, best rank first
# Top-down selection, as sort_grasps_top_down in mobiwork_ws (zerograsp_service.py):
TOP_DOWN_THRESH = 0.50       # keep grasps whose approach is within 60 deg of vertical (cos > 0.5)
TOP_DOWN_WEIGHT = 3.0        # rank bonus per unit of top-down alignment
CENTER_WEIGHT = 1.0          # rank penalty per object diagonal of distance from the object's center
COLLISION_THRESH = 0.01      # m, GraspNet model-free collision check; <= 0 disables it
GRASPNET_WIDTH_SCALE = 1.2   # pred_decode inflates every predicted width by this safety factor
GRASP_DEPTH_ADJUSTMENT = 0.005   # m deeper along the grasp approach axis; 0 restores the original pose
# GraspNet was trained with camera frames turned 180 deg about the optical axis relative to
# ours (x right, y down): unturned, it sees no object at all (objectness 0 on every seed).
GRASPNET_CAMERA_ROLL = np.diag([-1.0, -1.0, 1.0])
MIN_OBJECTNESS = 0.5         # pick only grasps on seeds the network thinks are on an object (pred_decode's rule)
GRASP_HISTORY = 3            # predictions remembered: an object with no grasp passing the thresholds now
                             # takes the best passing ones of these, moved to where it is now
HISTORY_MATCH = 0.035        # m: a past detection, moved with the belt, is the same object if this close
GRASPS_PRINTED = 5           # best top-down candidates printed per object after each prediction
GRASPS_DRAWN = 50            # best GraspNet grasps of the round drawn in the MuJoCo viewer


# ------------------------------------------------------------------ perception (depth only)

@dataclass
class ScenePerception:
    """Geometry shared with control; all positions are expressed in world axes."""

    table_z: float | None
    container: dict | None
    objects: list
    grasps: list = field(default_factory=list)   # GraspNet grasps of this inspection round
    container_hint: dict | None = None   # container not accepted yet: where the wrist should look next
    occupied: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))   # occupied map squares (container XY)
    head_objects: list = field(default_factory=list)   # fresh head-only detections for velocity estimation
    observed_at: float | None = None   # simulated time of the depth observations
    velocity_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))   # world m/s, estimated from head depth
    supports: list = field(default_factory=list)   # raised supports (the conveyor): footprint and top height


@dataclass
class ContainerConfirmation:
    """Keep the first complete single-camera fit while waiting for confirmation."""

    container: dict | None = None
    camera: str | None = None
    first_seen_at: float | None = None

    def fallback(self, fits, sim_time):
        if self.container is None:
            for camera, fit in fits.items():
                if fit is not None and fit["complete"]:
                    self.container = deepcopy(fit)   # later views must not change the saved geometry
                    self.camera = camera
                    self.first_seen_at = sim_time
                    break
        if self.first_seen_at is not None and sim_time - self.first_seen_at >= CONTAINER_CONFIRMATION_TIMEOUT:
            return self.container
        return None


def camera_pose(sim, camera):
    """Optical frame of a camera (x right, y down, z forward) in world coordinates."""
    camera_id = sim.model.camera(camera).id
    # MuJoCo cameras look along -Z with +Y up.
    rotation = sim.data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1, -1, -1])
    return rotation, sim.data.cam_xpos[camera_id].copy()


def project_world(sim, points, camera):
    """Pixel coordinates of world points in a camera image."""
    rotation, position = camera_pose(sim, camera)
    optical = (np.atleast_2d(points) - position) @ rotation
    K = sim.intrinsics("color" if camera.endswith("color") else "depth")
    return optical[:, :2] / optical[:, 2, None] * np.diag(K)[:2] + K[:2, 2]


def depth_points(sim, camera="head"):
    """One depth image back-projected to world points; pixels without a measurement are dropped."""
    depth = sim.depth(camera)
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    K = sim.intrinsics("depth")
    optical = np.column_stack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z))
    rotation, position = camera_pose(sim, f"{camera}_depth")
    return optical @ rotation.T + position


def estimate_table_height(points):
    """Find the dominant horizontal support surface from depth, in world Z."""
    if len(points) < 100:
        raise RuntimeError("Too few valid depth points to estimate the table")
    z = points[:, 2]
    bins = np.arange(np.percentile(z, 1) - 0.01, np.percentile(z, 99) + 0.012, 0.002)
    counts, edges = np.histogram(z, bins)
    peak = edges[np.argmax(counts)] + 0.001
    return float(np.median(z[np.abs(z - peak) < 0.004]))

RAISED_SUPPORT_EXTENT = 0.50   # m: a cluster longer than this is a support (the conveyor), not an object
SUPPORT_LAYER = 0.009          # m: points this close to a support's top belong to the support
# What of the conveyor GraspNet's input loses (the collision check always keeps the full cloud):
#   off   - nothing (the network sees belt, rails and side faces)
#   edges - rails and side faces only; the belt top stays as a flat support, as the table in training
#   layer - the whole belt layer: objects on it appear to float above the table
GRASPNET_BELT_MASK = os.environ.get("GRASPNET_BELT_MASK", "off")
BELT_EDGE_BAND = 0.015         # m inside the belt's long sides: the rails (10 mm) plus noise
BELT_MASK_MARGIN = 0.01        # m outside the belt's footprint: its side faces, measured with noise


def connected_voxels(voxels, min_voxels=25):
    """Voxel groups joined by 11 mm neighbours; groups smaller than min_voxels are noise."""
    if len(voxels) < min_voxels:
        return []
    pairs = cKDTree(voxels).query_pairs(0.011, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
        shape=(len(voxels), len(voxels)),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return [voxels[labels == index] for index in np.flatnonzero(sizes >= min_voxels)]


def depth_clusters(points, table_z, supports=None):
    """Voxelize foreground and cluster by 3D distance; no RGB or object IDs.

    A cluster longer than RAISED_SUPPORT_EXTENT is a raised support (the conveyor) with the
    objects standing on it merged in: its top layer is removed, as the table's is, and what
    stands on it is clustered again. If `supports` is a list, each support's footprint and
    top height are appended to it.
    """
    foreground = points[points[:, 2] > table_z + 0.009]
    if len(foreground) < 30:
        return []
    _, inverse = np.unique(
        np.floor(foreground / 0.0035).astype(int), axis=0, return_inverse=True,
    )
    counts = np.bincount(inverse)
    voxels = np.column_stack([
        np.bincount(inverse, weights=foreground[:, axis]) / counts
        for axis in range(3)
    ])
    clusters = []
    for cluster in connected_voxels(voxels):
        if np.ptp(cluster[:, :2], axis=0).max() > RAISED_SUPPORT_EXTENT:
            support_z = estimate_table_height(cluster)
            if supports is not None:
                layer = cluster[np.abs(cluster[:, 2] - support_z) < SUPPORT_LAYER]
                center, size, yaw, _ = fit_rectangle_xy(layer)
                supports.append({"center_world": center, "size_xy": size, "yaw": yaw, "top_z": support_z})
            clusters += connected_voxels(cluster[cluster[:, 2] > support_z + SUPPORT_LAYER])
        else:
            clusters.append(cluster)
    return clusters

def fit_rectangle_xy(points):
    """Robust minimum-area rectangle, including its yaw and four corners."""
    xy = points[:, :2]
    origin = np.median(xy, axis=0)
    best = None
    for yaw in np.linspace(-np.pi / 4, np.pi / 4, 181, endpoint=False):
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        local = (xy - origin) @ rotation
        lower, upper = np.percentile(local, [0.5, 99.5], axis=0)
        area = np.prod(upper - lower)
        if best is None or area < best[0]:
            best = (area, yaw, rotation, lower, upper)
    _, yaw, rotation, lower, upper = best
    center = origin + rotation @ ((lower + upper) / 2)
    return center, upper - lower, float(yaw), rotation


def fit_container(points, all_points, table_z):
    """Infer a planning model of the existing container; never edit sim.model."""
    center, size, yaw, rotation = fit_rectangle_xy(points)
    if min(size) < 0.12 or max(size) > 0.5:
        return None
    top = float(np.percentile(points[:, 2], 98))
    if not 0.025 < top - table_z < 0.3:
        return None
    local = (points[:, :2] - center) @ rotation
    # Require support near all four boundaries, not just a long arm-shaped cluster.
    edge_counts = [
        np.count_nonzero(np.abs(local[:, axis] - sign * size[axis] / 2) < 0.012)
        for axis in range(2) for sign in (-1, 1)
    ]
    if min(edge_counts) < 10:
        return None
    # Three supported corners are enough; the rectangular fit estimates the hidden fourth.
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corner_counts = [
        int(np.count_nonzero(np.all(np.abs(local - sign * size / 2) < 0.015, axis=1)))
        for sign in signs
    ]
    cap = local[points[:, 2] > top - 0.008]
    widths = []
    for axis in range(2):
        for sign in (-1, 1):
            distance = size[axis] / 2 - sign * cap[:, axis]
            strip = distance[(distance >= 0) & (distance < 0.016)]
            if len(strip) > 5:
                widths.append(np.percentile(strip, 85))
    thickness = float(np.clip(np.median(widths) if widths else 0.01, 0.003, 0.016))
    opening = size - 2 * thickness
    floor_local = (all_points[:, :2] - center) @ rotation
    floor_mask = (
        (np.abs(floor_local) < np.maximum(opening / 2 - 0.015, 0.01)).all(axis=1)
        & (all_points[:, 2] > table_z - 0.005)
        & (all_points[:, 2] < min(top - 0.008, table_z + 0.025))
    )
    floor_z = float(np.median(all_points[floor_mask, 2])) if floor_mask.sum() >= 30 else table_z + 0.005
    corners_xy = signs * opening / 2 @ rotation.T + center
    outer_xy = signs * size / 2 @ rotation.T + center
    return {
        "center_world": np.array([*center, table_z]), "yaw": yaw,
        "outer_size_xy": size, "opening_size_xy": opening,
        "floor_z": floor_z, "rim_z": top,
        "opening_corners_world": np.c_[corners_xy, np.full(4, top)],
        "outer_corners_world": np.c_[outer_xy, np.full(4, top)],
        "corner_support": corner_counts,
        # Enough corner support to start the confirmation timer.
        "complete": sum(n >= MIN_CORNER_POINTS for n in corner_counts) >= MIN_CORNERS_PER_CAMERA,
    }


def container_local(container, xy):
    """XY in the container frame, whose axes run along its walls."""
    c, s = np.cos(container["yaw"]), np.sin(container["yaw"])
    return (np.asarray(xy, float) - container["center_world"][:2]) @ np.array([[c, -s], [s, c]])


def thin(points, voxel=CONTAINER_VOXEL):
    """One point per voxel (their mean): keeps the accumulated views small."""
    if len(points) == 0:
        return points
    _, inverse = np.unique(np.floor(points / voxel).astype(int), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    counts = np.bincount(inverse)
    return np.column_stack([np.bincount(inverse, weights=points[:, axis]) / counts for axis in range(3)])


def fit_walls(points, table_z):
    """Fit container walls, excluding oversized clusters such as the conveyor."""
    walls = []
    for cluster in depth_clusters(points, table_z):
        # Robust XY span: ignore the outermost 1% of depth samples.
        bounds = np.percentile(cluster[:, :2], [1, 99], axis=0)
        extent = np.max(bounds[1] - bounds[0])

        near_table = np.percentile(cluster[:, 2], 1) < table_z + 0.04
        if near_table and 0.12 < extent < 0.50:
            walls.append(cluster)

    return fit_container(np.concatenate(walls), points, table_z) if walls else None

def containers_agree(a, b):
    """The same container from two viewpoints: center, side lengths and yaw within tolerance.

    A rectangle's yaw is defined modulo 90 deg, and its sides may come in either order.
    """
    yaw = (a["yaw"] - b["yaw"] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return bool(
        np.linalg.norm(a["center_world"][:2] - b["center_world"][:2]) < CONTAINER_AGREE_DISTANCE
        and abs(yaw) < CONTAINER_AGREE_YAW
        and np.all(np.abs(np.sort(a["outer_size_xy"]) - np.sort(b["outer_size_xy"])) < CONTAINER_AGREE_DISTANCE)
    )


def seen_corners(fit):
    """XY of the corners a fit has depth support at."""
    return fit["outer_corners_world"][np.array(fit["corner_support"]) >= MIN_CORNER_POINTS, :2]


def corners_covered(a, b):
    """Every corner of the container is seen by at least one of the two fits (matched by position)."""
    seen = np.concatenate([seen_corners(a), seen_corners(b)])
    return all(np.min(np.linalg.norm(seen - corner[:2], axis=1)) < 2 * CONTAINER_AGREE_DISTANCE
               for corner in a["outer_corners_world"])


def locate_container(views, table_z, memory, confirmation=None, sim_time=0.0):
    """Cross-check camera fits, falling back to a saved complete fit after a timeout.

    Every view so far is kept in `memory`, one thinned cloud per camera, so corners seen from
    different arm poses add up. The two cameras see the container from different viewpoints:
    a fit cut short in one does not match the other. The container is accepted when each camera
    sees at least MIN_CORNERS_PER_CAMERA corners, together they see all four, and their fits
    agree. With a confirmation tracker, a complete single-camera fit is also accepted after
    CONTAINER_CONFIRMATION_TIMEOUT simulation seconds without confirmation.
    Returns (container or None, hint of where the wrist should look next or None).
    """
    for camera, points in views.items():
        keep = (points[:, 2] > table_z - 0.005) & (points[:, 2] < table_z + 0.3)
        memory[camera] = thin(np.concatenate([memory.get(camera, np.empty((0, 3))), points[keep]]))
    fits = {camera: fit_walls(cloud, table_z) for camera, cloud in memory.items()}
    describe = ", ".join(f"{camera} " + ("not found" if fit is None else f"corners {fit['corner_support']}")
                         for camera, fit in fits.items())
    head, wrist = fits.get("head"), fits.get("wrist")
    fallback = confirmation.fallback(fits, sim_time) if confirmation is not None else None

    def enough(fit):
        return fit is not None and sum(n >= MIN_CORNER_POINTS for n in fit["corner_support"]) >= MIN_CORNERS_PER_CAMERA

    if enough(head) and enough(wrist):
        if containers_agree(head, wrist) and corners_covered(head, wrist):
            merged = fit_walls(np.concatenate(list(memory.values())), table_z)
            container = merged if merged is not None else head
            print(f"Container: head and wrist agree ({describe}); both cameras: corners {container['corner_support']}")
            return container, None
    # Prefer agreement above, but stop inspecting indefinitely for a second camera.
    if fallback is not None:
        print(f"Container: accepting saved {confirmation.camera} estimate after "
              f"{sim_time - confirmation.first_seen_at:.1f} s without confirmation")
        return fallback, None
    if enough(head) and enough(wrist):
        print(f"Container: head and wrist disagree or miss the same corner ({describe}), looking again")
    else:
        print(f"Container: waiting for both cameras ({describe})")
    # The wrist looks at the corners it has not seen; before its first fit, at the head's corners.
    if wrist is not None:
        return None, wrist
    if head is not None:
        return None, {**head, "corner_support": [0, 0, 0, 0]}
    return None, None


def container_map(container, points, gripper, held=None):
    """Occupancy of the container's inside from depth: centers (container XY) of the MAP_STEP
    squares where something stands above the floor.

    Points of the gripper itself (near the TCP, above its fingertips) are left out: after a
    release it hangs over what it just placed, which the run remembers anyway. `held`
    (xy, radius, bottom z) leaves out the object in the gripper, not what stands below it.
    """
    floor = container["floor_z"]
    local = container_local(container, points[:, :2])
    gripper_points = ((np.linalg.norm(points[:, :2] - gripper[:2], axis=1) < 0.07)
                      & (points[:, 2] > gripper[2] - FINGER_REACH))
    if held is not None:
        xy, radius, bottom = held
        gripper_points |= (np.linalg.norm(points[:, :2] - xy, axis=1) < radius) & (points[:, 2] > bottom)
    # The walls' inner faces stand above the floor too: a band along them is left out, as no
    # footprint comes closer than WALL_MARGIN to a wall anyway.
    standing = (
        np.all(np.abs(local) < np.asarray(container["opening_size_xy"]) / 2 - WALL_MARGIN, axis=1)
        & (points[:, 2] > floor + STANDING_HEIGHT) & (points[:, 2] < floor + 0.25) & ~gripper_points
    )
    squares, counts = np.unique(np.floor(local[standing] / MAP_STEP).astype(int), axis=0, return_counts=True)
    return (squares[counts >= MAP_MIN_POINTS] + 0.5) * MAP_STEP


def cell_centers(container):
    """Centers (container XY) of the release cells: as many CELL_SIZE cells as fit in the opening
    minus WALL_MARGIN on each side, so that the outer cells keep their footprints off the walls."""
    usable = np.asarray(container["opening_size_xy"], float) - 2 * WALL_MARGIN
    cols, rows = np.maximum(np.floor(usable / CELL_SIZE).astype(int), 1)
    cell = usable / [cols, rows]
    return np.array([[(col - (cols - 1) / 2) * cell[0], (row - (rows - 1) / 2) * cell[1]]
                     for row in range(rows) for col in range(cols)])


def release_spots(plan, container, occupied):
    """Where the held object can be released, best first.

    Candidates: the cells, then every PLACE_STEP across the opening (where the fixed cells are
    blocked, a gap between objects may still fit). At each candidate, the TCP pose that holds
    the object's center over it (carry_pose) is applied to the object's footprint, held
    rigidly in the TCP frame since the grasp: that is where it will stand. A spot is free if
    that footprint stays WALL_MARGIN inside the walls and PLACE_MARGIN off every occupied square
    of the depth map. Only depth: footprints remembered where they were planned would block
    empty spots, since objects land 1-3 cm off, while depth from above the container's center
    sees where they really are.
    Order: free cells (farthest from the robot first: later carries pass fewer placed objects),
    then free spots of the search, farthest first; with nothing free, the least covered spot.
    A container with a single cell (the box) has no cells: its free spots come corners first.
    Each: xy (world), pose (TCP at carry height), footprint (4 x 3, world, at the floor), free, cell.
    """
    half = np.asarray(container["opening_size_xy"], float) / 2
    inner = half - WALL_MARGIN
    c, s = np.cos(container["yaw"]), np.sin(container["yaw"])
    walls = np.array([[c, -s], [s, c]])   # container axes in world
    taken = occupied.reshape(-1, 2)
    grid = np.stack(np.meshgrid(*[np.arange(-h, h + 1e-9, PLACE_STEP) for h in half], indexing="ij"), -1)
    cells = cell_centers(container)
    # The box fits a single cell, in the middle: an object there leaves no room for another
    # one along the walls. Without cells, the search packs objects into the corners instead.
    corners_first = len(cells) == 1
    candidates = ([] if corners_first else [(local, True) for local in cells]) + \
                 [(local, False) for local in grid.reshape(-1, 2)]
    spots = []
    for local, cell in candidates:
        xy = container["center_world"][:2] + walls @ local
        pose = carry_pose(plan, xy, plan["carry_z"])
        corners = container_local(container, (pose @ plan["footprint_tcp"].T).T[:, :2])   # container XY
        inside = bool(np.all(np.abs(corners) <= inner))
        if not inside and not cell:
            continue   # searched spots only where the object fits between the walls
        # Occupied squares within the footprint (a rectangle: corner 0 -> 1 and 0 -> 3 are its sides).
        sides = np.array([corners[1] - corners[0], corners[3] - corners[0]])
        lengths = np.linalg.norm(sides, axis=1)
        along = (taken - corners.mean(axis=0)) @ (sides / lengths[:, None]).T
        covered = int(np.count_nonzero(np.all(np.abs(along) < lengths / 2 + PLACE_MARGIN, axis=1)))
        footprint = container["center_world"][:2] + corners @ walls.T
        spots.append({"xy": xy, "pose": pose, "footprint": np.c_[footprint, np.full(4, container["floor_z"])],
                      "free": inside and covered == 0, "cell": cell, "inside": inside, "covered": covered})

    def order(spot):
        distance = -np.linalg.norm(spot["xy"])
        if spot["free"] and corners_first:   # farthest from the container's center: a corner, against the walls
            return (0, False, -np.linalg.norm(spot["xy"] - container["center_world"][:2]))
        if spot["free"]:
            return (0, not spot["cell"], distance)
        return (1, not spot["inside"], spot["covered"], distance)

    return sorted(spots, key=order)


def landing_area(container, spots):
    """The area the held object may cover once released (world XY, every PLACE_STEP / 2): the
    points inside the footprint of at least one free spot. Drawn in green, it shows where the
    whole object can be, not only where its center can go."""
    half = np.asarray(container["opening_size_xy"], float) / 2
    grid = np.stack(np.meshgrid(*[np.arange(-h, h + 1e-9, PLACE_STEP / 2) for h in half], indexing="ij"), -1)
    c, s = np.cos(container["yaw"]), np.sin(container["yaw"])
    points = container["center_world"][:2] + grid.reshape(-1, 2) @ np.array([[c, -s], [s, c]]).T
    covered = np.zeros(len(points), bool)
    for spot in spots:
        if spot["free"]:
            corners = spot["footprint"][:, :2]
            sides = np.array([corners[1] - corners[0], corners[3] - corners[0]])
            lengths = np.linalg.norm(sides, axis=1)
            along = (points - corners.mean(axis=0)) @ (sides / lengths[:, None]).T
            covered |= np.all(np.abs(along) <= lengths / 2, axis=1)
    return points[covered]


def camera_points(sim, camera, frames=3):
    """Several depth images of one camera merged (their noise and missing pixels differ), robot base removed."""
    points = np.concatenate([depth_points(sim, camera) for _ in range(frames)])
    return points[np.hypot(points[:, 0], points[:, 1]) > BASE_RADIUS]


def perceive_objects(points, table_z, footprint=None, observed_at=None, trace=False, supports=None):
    """Reuse the same depth geometry for fused detections and head-only motion samples."""
    clusters = [
        cluster for cluster in depth_clusters(points, table_z, supports)
        if np.percentile(cluster[:, 2], 1) < table_z + 0.04   # robot links in the air do not touch the table
    ]
    objects = []
    for cluster in clusters:
        if trace:
            lo, hi = cluster.min(axis=0), cluster.max(axis=0)
        center, size, yaw, _ = fit_rectangle_xy(cluster)
        height = float(np.percentile(cluster[:, 2], 99) - table_z)
        if footprint is not None and np.all(
            np.abs(container_local(footprint, center)) < footprint["outer_size_xy"] / 2 + 0.01
        ):
            continue  # the container itself, or an object already in it
        if 0.02 < height < 0.25 and 0.01 < size.min() < MAX_OPENING - 0.005 and size.max() < 0.2:
            objects.append({"center": center, "size": size, "yaw": yaw, "height": height,
                            "observed_at": observed_at})
    return objects


def head_motion_objects(objects, container):
    """Keep container-wall fragments out of the velocity fit, allowing for fit uncertainty."""
    return [obj for obj in objects if np.any(
        np.abs(container_local(container, obj["center"])) > np.asarray(container["outer_size_xy"]) / 2 + 0.05
    )]


def perception(sim, table_z=None, container=None, cameras=("head",), frames=3, container_memory=None,
               container_confirmation=None, views=None):
    """PERCEPTION: fit geometry, and retain head-only detections for motion estimation.

    Accepted container geometry is kept; its occupancy is measured again at every call.
    `views` (camera -> world points), captured beforehand, lets a worker thread run this on a
    frozen copy of the simulation (see compute_while_running).
    """
    observed_at = sim.time
    if views is None:
        views = {camera: camera_points(sim, camera, frames) for camera in cameras}
    points = np.concatenate(list(views.values()))
    if table_z is None:
        table_z = estimate_table_height(points)
    hint = None
    if container is None:
        container, hint = locate_container(views, table_z, {} if container_memory is None else container_memory,
                                           container_confirmation, observed_at)
    footprint = container if container is not None else hint
    supports = []
    objects = perceive_objects(points, table_z, footprint, observed_at, trace=True, supports=supports)
    head_objects = (objects if cameras == ("head",) else
                    perceive_objects(views["head"], table_z, footprint, observed_at) if "head" in views else [])
    occupied = (container_map(container, points, inspect_kinematics(sim)["T_world_tcp"][:3, 3])
                if container is not None else np.empty((0, 2)))
    return ScenePerception(table_z, container, objects, container_hint=hint, occupied=occupied,
                           head_objects=head_objects, observed_at=observed_at, supports=supports)


def merge_inspection_objects(previous, observed):
    """Return (objects, fresh_fallback); use fresh detections if none match the old view."""
    merged = list(previous)
    if not previous:
        return list(observed), False
    if not observed:
        return merged, False
    distance = np.linalg.norm(
        np.array([item["center"] for item in previous])[:, None]
        - np.array([item["center"] for item in observed])[None], axis=2,
    )
    # One-to-one matching prevents two detections from overwriting the same object.
    cost = np.where(distance < 0.035, distance, 1e6)
    rows, columns = linear_sum_assignment(cost)
    matched = set()
    for row, column in zip(rows, columns):
        if distance[row, column] >= 0.035:
            continue
        matched.add(column)
        # Occlusion lowers measured height: retain the more complete observation.
        if observed[column]["height"] >= previous[row]["height"]:
            merged[row] = observed[column]
    if not matched:
        return list(observed), True   # the old positions no longer describe this view
    merged.extend(item for index, item in enumerate(observed) if index not in matched)
    return merged, False


# ------------------------------------------------------------------ kinematics

# ------------------------------------------------------------------ computing while the simulation runs
# The world does not wait for the robot to think: perception, GraspNet and IK run in a worker
# thread while the main thread keeps stepping the simulation in real time (the arm holds its
# commanded pose, the belt keeps moving). Rendering stays on the main thread, which owns the
# OpenGL context: depth is captured first, and the worker gets a frozen copy of the state.

def frozen(sim, at=None):
    """A copy of the simulation state for a worker thread: shared model, copied data, fixed clock."""
    data = mujoco.MjData(sim.model)
    data.qpos[:], data.qvel[:] = sim.data.qpos, sim.data.qvel
    mujoco.mj_forward(sim.model, data)
    return SimpleNamespace(model=sim.model, data=data, time=sim.time if at is None else at,
                           time_limit=getattr(sim, "time_limit", None))


def compute_while_running(sim, work, on_step=None):
    """Run work() in a worker thread while the simulation keeps stepping at real-time pace with
    the controls unchanged. Returns work()'s result, or raises its exception."""
    result = {}

    def worker():
        try:
            result["value"] = work()
        except BaseException as error:   # handed to the main thread
            result["error"] = error

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    wall_start, sim_start = time.perf_counter(), sim.time
    while thread.is_alive():
        if sim.time - sim_start < time.perf_counter() - wall_start:
            sim.step()   # may raise OutOfTime: the daemon worker is then abandoned
            if on_step is not None:
                on_step()
        else:
            thread.join(timeout=0.001)
    if "error" in result:
        raise result["error"]
    return result["value"]


def hold_until(sim, t, on_step=None):
    """Keep the controls and step until simulated time t."""
    while sim.time < t:
        sim.step()
        if on_step is not None:
            on_step()


def inspect_kinematics(sim, q=None, data=None):
    """Forward kinematics and the world Jacobian evaluated at the virtual TCP."""
    model = sim.model
    # Scratch data lets IK try joint values without moving the simulation.
    data = mujoco.MjData(model) if data is None else data
    data.qpos[:] = sim.data.qpos
    joints = [model.joint(f"joint{i}") for i in range(1, 7)]
    qpos_ids = np.array([joint.qposadr[0] for joint in joints])
    dof_ids = np.array([joint.dofadr[0] for joint in joints])
    if q is not None:
        data.qpos[qpos_ids] = q
    mujoco.mj_forward(model, data)

    wrist_id = model.body("link6").id
    rotation = data.xmat[wrist_id].reshape(3, 3).copy()
    position = data.xpos[wrist_id] + rotation @ TCP_OFFSET
    # Top three rows are linear velocity; bottom three are angular velocity.
    jacobian = np.zeros((6, model.nv))
    mujoco.mj_jac(model, data, jacobian[:3], jacobian[3:], position, wrist_id)
    T_world_tcp = np.eye(4)
    T_world_tcp[:3, :3], T_world_tcp[:3, 3] = rotation, position
    return {
        "q": data.qpos[qpos_ids].copy(),
        "T_world_tcp": T_world_tcp,
        "jacobian": jacobian[:, dof_ids],
    }


def solve_ik(sim, T_world_goal, kin=None):
    if kin is None:
        kin = inspect_kinematics(sim)

    q = kin["q"].copy()
    joint_ids = [sim.model.joint(f"joint{i}").id for i in range(1, 7)]
    limits = sim.model.jnt_range[joint_ids]
    data = mujoco.MjData(sim.model)

    damping = 0.01
    rotation_weight = 0.1

    for _ in range(200):
        T_world_tcp = kin["T_world_tcp"]
        R = T_world_tcp[:3, :3]

        # Express the goal pose relative to the current TCP frame.
        T_tcp_goal = np.linalg.solve(T_world_tcp, T_world_goal)
        position_error = T_tcp_goal[:3, 3]
        rotation_error = Rotation.from_matrix(T_tcp_goal[:3, :3]).as_rotvec()

        if (
            np.linalg.norm(position_error) < 1e-4
            and np.linalg.norm(rotation_error) < 1e-3
        ):
            return q.copy()

        # Reuse the TCP Jacobian, expressing its rows in TCP axes.
        J_world = kin["jacobian"]
        J = np.vstack((R.T @ J_world[:3], rotation_weight * R.T @ J_world[3:]))
        error = np.r_[position_error, rotation_weight * rotation_error]
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), error)

        dq *= min(1.0, 0.1 / max(np.linalg.norm(dq), 1e-12))
        q = np.clip(q + dq, limits[:, 0], limits[:, 1])
        kin = inspect_kinematics(sim, q=q, data=data)

    raise RuntimeError("IK did not converge; no motion commanded.")


def solve_ik_seeded(sim, T_world_goal, seeds):
    """IK from several seeds: the solution farthest from the joint limits."""
    limits = np.array([sim.model.joint(f"joint{i}").range for i in range(1, 7)])
    best = None
    for seed in seeds:
        try:
            q = solve_ik(sim, T_world_goal, kin=inspect_kinematics(sim, q=seed))
        except RuntimeError:
            continue
        margin = np.min(np.minimum(q - limits[:, 0], limits[:, 1] - q))
        if best is None or margin > best[1]:
            best = (q, margin)
    if best is None:
        raise RuntimeError("IK did not converge from any seed.")
    return best[0]


def tcp_pose(position, theta, psi, tilt=0.0):
    """Downward TCP, optionally tilted away from the robot by `tilt` radians."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYZ", [theta, np.pi - tilt, psi]).as_matrix()
    T[:3, 3] = position
    return T


# ------------------------------------------------------------------ motion

def move_joints(sim, q_goal, duration=3.0, on_step=None, settling_time=0.5):
    """Track a smooth joint trajectory, then optionally hold the goal."""
    if duration <= 0 or settling_time < 0:
        raise ValueError("duration must be positive and settling_time nonnegative")

    q_start = inspect_kinematics(sim)["q"]
    dt = sim.model.opt.timestep
    steps = max(1, int(np.ceil(duration / dt)))
    settling_steps = int(np.ceil(settling_time / dt))

    for k in range(1, steps + settling_steps + 1):
        s = min(k / steps, 1.0)
        blend = 10 * s**3 - 15 * s**4 + 6 * s**5
        sim.data.ctrl[:6] = q_start + blend * (q_goal - q_start)

        sim.step()
        if on_step is not None:
            on_step()


def joint_move_duration(q_start, q_goal, min_duration=0.5):
    """Shared timing for execution and interception planning."""
    distance = np.abs(q_goal - q_start)
    # A minimum-jerk profile peaks at 1.875 times the average speed.
    return float(max(min_duration, 1.875 * np.max(distance / JOINT_SPEED)))


def move_to(sim, q_goal, on_step=None, settle=0.0, min_duration=0.5):
    """One end-to-end joint trajectory, as fast as the joint speed limits allow."""
    duration = joint_move_duration(inspect_kinematics(sim)["q"], q_goal, min_duration)
    move_joints(sim, q_goal, duration=duration, on_step=on_step, settling_time=settle)


def command_gripper(sim, opening, duration=0.4, hold=0.2, on_step=None):
    """opening is the full aperture in metres; actuator 6 takes half of it."""
    opening = float(np.clip(opening, 0, MAX_OPENING))
    start = float(sim.data.ctrl[6])
    steps = max(1, int(np.ceil(duration / sim.model.opt.timestep)))
    hold_steps = int(np.ceil(hold / sim.model.opt.timestep))
    for k in range(1, steps + hold_steps + 1):
        s = min(k / steps, 1.0)
        blend = 10 * s**3 - 15 * s**4 + 6 * s**5
        sim.data.ctrl[6] = start + blend * (opening / 2 - start)
        sim.step()
        if on_step is not None:
            on_step()


def gripper_opening(sim):
    """Measured aperture between the fingers, m."""
    return 2 * float(sim.data.qpos[sim.model.joint("joint7").qposadr[0]])


# ------------------------------------------------------------------ grasp generation (GraspNet)

_graspnet = None


def load_graspnet():
    """Build the network and load its weights once; later calls reuse it."""
    global _graspnet
    if _graspnet is None:
        import torch   # imported here: the rest of the solution does not need it
        for folder in ("utils", "dataset", "models"):
            path = os.path.join(GRASPNET_ROOT, folder)
            if path not in sys.path:
                sys.path.insert(0, path)   # ahead of any installed package also named graspnet
        from graspnet import GraspNet, pred_decode
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        net = GraspNet(
            input_feature_dim=0, num_view=300, num_angle=12, num_depth=4,
            cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        ).to(device)
        # Local, trusted checkpoint: it also stores the optimizer state, hence weights_only=False.
        checkpoint = torch.load(GRASPNET_CHECKPOINT, map_location=device, weights_only=False)
        net.load_state_dict(checkpoint["model_state_dict"])
        net.eval()
        print(f"GraspNet loaded from {GRASPNET_CHECKPOINT} on {device}")
        _graspnet = (net, pred_decode, torch, device)
    return _graspnet


def grasp_collisions(predictions, cloud):
    """GraspNet's model-free collision check (its own gripper model, not the Piper's)."""
    try:
        from collision_detector import ModelFreeCollisionDetector   # needs open3d
    except ImportError as error:
        print(f"GraspNet: collision check skipped ({error})")
        return np.zeros(len(predictions), bool)
    # detect() reads only these arrays, so graspnetAPI's GraspGroup is not needed.
    group = SimpleNamespace(
        widths=predictions[:, 1], heights=predictions[:, 2], depths=predictions[:, 3],
        rotation_matrices=predictions[:, 4:13].reshape(-1, 3, 3), translations=predictions[:, 13:16],
    )
    detector = ModelFreeCollisionDetector(cloud, voxel_size=0.005)
    return detector.detect(group, approach_dist=0.05, collision_thresh=COLLISION_THRESH)


def container_mask(container, points):
    """Points over the container's footprint: its walls, and objects already placed in it."""
    return np.all(
        np.abs(container_local(container, points[:, :2]))
        < container["outer_size_xy"] / 2 + CONTAINER_MASK_MARGIN, axis=1,
    )


def belt_mask(supports, points, mode=GRASPNET_BELT_MASK):
    """Points of the raised supports (the conveyor) to keep out of GraspNet's input; see GRASPNET_BELT_MASK.

    Unlike container_mask, this is a height cut: the objects standing on the belt are kept.
    """
    masked = np.zeros(len(points), bool)
    if mode == "off":
        return masked
    for support in supports:
        local = container_local(support, points[:, :2])
        half = np.asarray(support["size_xy"]) / 2
        inside = np.all(np.abs(local) < half + BELT_MASK_MARGIN, axis=1)
        low = points[:, 2] < support["top_z"] + SUPPORT_LAYER
        if mode == "layer":
            masked |= inside & low
        elif mode == "edges":
            across = int(np.argmin(support["size_xy"]))
            masked |= inside & low & (np.abs(local[:, across]) > half[across] - BELT_EDGE_BAND)
        else:
            raise ValueError(f"GRASPNET_BELT_MASK must be off, edges or layer, not {mode!r}")
    return masked


def print_objectness(camera, objects, seeds_world, objectness):
    """DEBUG: GraspNet's objectness on the seeds over each perceived object's footprint."""
    for number, item in enumerate(objects):
        c, s = np.cos(item["yaw"]), np.sin(item["yaw"])
        local = (seeds_world[:, :2] - item["center"]) @ np.array([[c, -s], [s, c]])
        on = objectness[np.all(np.abs(local) < np.asarray(item["size"]) / 2 + 0.01, axis=1)]
        stats = (f"{len(on)} seeds, objectness max {on.max():.2f}, mean {on.mean():.2f}, "
                 f"{np.count_nonzero(on >= MIN_OBJECTNESS)} >= {MIN_OBJECTNESS}") if len(on) else "no seeds"
        print(f"  objectness ({camera}, belt mask {GRASPNET_BELT_MASK}) "
              f"object {number} at {np.round(item['center'], 3)}: {stats}")


def capture_grasp_views(sim, cameras=("head",), frames=3):
    """Depth for GraspNet, rendered on the main thread: camera -> (world points, optical pose, time)."""
    return {camera: (np.concatenate([depth_points(sim, camera) for _ in range(frames)]),
                     *camera_pose(sim, f"{camera}_depth"), sim.time) for camera in cameras}


def predict_grasps(sim, table_z, objects, container, cameras=("head",), frames=3, supports=(), captured=None):
    """GRASP GENERATION: GraspNet on each camera's depth cloud around the perceived objects.

    The container is masked out of the network's input, so it proposes no grasp on the
    walls or on objects already placed; the collision check still gets the full cloud,
    so grasps whose fingers would hit a wall are still removed. The conveyor is masked from
    the network's input as GRASPNET_BELT_MASK says; the collision check still sees all of it.
    The network was trained on single-view clouds in the camera optical frame: each camera
    is run on its own, in its own frame, and the grasps are brought back to world axes.
    Each grasp frame has x = approach, y = closing direction, z = x cross y.
    """
    if not objects:
        return []
    net, pred_decode, torch, device = load_graspnet()
    centers = np.array([item["center"] for item in objects])
    grasps = []
    if captured is None:
        captured = capture_grasp_views(sim, cameras, frames)
    for camera in cameras:
        points, camera_rotation, camera_position, observed_at = captured[camera]   # observed_at: depth time
        distance, _ = cKDTree(centers).query(points[:, :2])
        points = points[(distance < GRASPNET_CROP) & (points[:, 2] > table_z - 0.01)]
        in_container = container_mask(container, points)
        on_belt = belt_mask(supports, points) & ~in_container
        masked = in_container | on_belt
        if np.count_nonzero(~masked) < 500:
            continue
        rotation, position = camera_rotation, camera_position   # where the camera was at capture
        # Give the network the cloud in the frame it was trained on; the grasps come back
        # to world axes through the same rotation.
        rotation = rotation @ GRASPNET_CAMERA_ROLL
        cloud = ((points - position) @ rotation).astype(np.float32)
        net_cloud = cloud[~masked]
        index = np.random.choice(len(net_cloud), GRASPNET_POINTS, replace=len(net_cloud) < GRASPNET_POINTS)
        # The GraspNet code prints debug tensors in the forward pass and in pred_decode: silenced.
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            end_points = net({"point_clouds": torch.from_numpy(net_cloud[index][None]).to(device)})
            # pred_decode keeps only the seeds the network classifies as object, so weak grasps
            # never show. Decode every seed instead (all marked as object) and keep each one's
            # real objectness probability: everything can be printed and drawn, and picking
            # still applies MIN_OBJECTNESS.
            objectness = torch.softmax(end_points["objectness_score"][0].float(), dim=0)[1].cpu().numpy()
            every_seed = torch.zeros_like(end_points["objectness_score"])
            every_seed[:, 1] = 1
            # Rows, one per seed in order: score, width, height, depth, rotation (3x3 row-major),
            # translation, object id.
            predictions = pred_decode({**end_points, "objectness_score": every_seed})[0].cpu().numpy()
        # Apply once, so TCP poses, fingertip clearance and collision checks use the same depth.
        predictions[:, 3] += GRASP_DEPTH_ADJUSTMENT
        collides = (grasp_collisions(predictions, cloud) if COLLISION_THRESH > 0 and len(predictions)
                    else np.zeros(len(predictions), bool))
        print(f"GraspNet ({camera}): {len(predictions)} seeds decoded, "
              f"{np.count_nonzero(objectness >= MIN_OBJECTNESS)} on objects, "
              f"{np.count_nonzero(collides)} colliding; {np.count_nonzero(in_container)} container points masked, "
              f"{np.count_nonzero(on_belt)} belt points masked ({GRASPNET_BELT_MASK})")
        print_objectness(camera, objects, predictions[:, 13:16] @ rotation.T + position, objectness)
        # The width the network predicted, without pred_decode's 1.2 margin: the opening the
        # grasp needs, to compare with the gripper's 70 mm. The collision check above keeps the margin.
        grasps += [
            {
                "score": float(row[0]), "width": float(row[1]) / GRASPNET_WIDTH_SCALE, "depth": float(row[3]),
                "rotation": rotation @ row[4:13].reshape(3, 3),
                "center": rotation @ row[13:16] + position,
                "objectness": float(probability), "collides": bool(collision),
                "observed_at": observed_at,
            }
            for row, probability, collision in zip(predictions, objectness, collides)
        ]
    return sorted(grasps, key=lambda grasp: -grasp["score"])


def print_grasps(objects, limit=GRASPS_PRINTED):
    """Each object's top-down candidates (what picking tries, from target_grasps), best rank first.

    rank = score + TOP_DOWN_WEIGHT * top_down - CENTER_WEIGHT * off_center; obj is the network's
    probability that the grasp's seed lies on an object; tilt is the approach's angle from vertical.
    """
    for number, item in enumerate(objects):
        grasps = item["grasps"][:limit]
        kind = "grasps below the thresholds, by score" if item.get("relaxed") else "top-down grasps"
        print(f"Object {number} at {np.round(item['center'], 3)}: {len(item['grasps'])} {kind}"
              + (f", best {len(grasps)}:" if grasps else ""))
        if grasps:
            print("      rank  score   obj  tilt  width  depth  center [x y z] (m)        approach [x y z]")
        for grasp in grasps:
            center = np.array2string(grasp["center"], precision=3, floatmode="fixed", sign=" ")
            approach = np.array2string(grasp["rotation"][:, 0], precision=2, floatmode="fixed", sign=" ")
            tilt = np.degrees(np.arccos(np.clip(grasp["top_down"], -1, 1)))
            print(f"      {grasp['rank']:.2f}  {grasp['score']:.3f}  {grasp['objectness']:.2f}  {tilt:3.0f}°  "
                  f"{grasp['width'] * 1000:3.0f}mm  {grasp['depth'] * 1000:3.0f}mm  {center}  {approach}")


def target_grasps(target, grasps, table_z, relaxed=False):
    """Top-down grasps on one perceived object, best first.

    Same selection as sort_grasps_top_down (mobiwork_ws):
        rank = score + TOP_DOWN_WEIGHT * top_down - CENTER_WEIGHT * off_center
    Two adaptations to this cell:
      - top_down is the alignment of the approach with world down, not with the camera
        axis: the head camera looks about 32 deg away from vertical;
      - off_center uses the perceived footprint (center, diagonal) in place of a YOLO box.
    relaxed (an object that failed, or that no view gave a confident grasp for): drop the
    objectness and top-down thresholds and take the best score. What stays is physical: from
    above at all (from below would drive through the table), fits the gripper, fingertips
    above the table, and GraspNet's collision check.
    """
    c, s = np.cos(target["yaw"]), np.sin(target["yaw"])
    rotation = np.array([[c, -s], [s, c]])
    diagonal = float(np.linalg.norm(target["size"])) + 1e-6
    selected = []
    for grasp in grasps:
        local = (grasp["center"][:2] - target["center"]) @ rotation
        approach = grasp["rotation"][:, 0]
        top_down = float(-approach[2])   # cosine between the approach and world down
        tips = grasp["center"] + grasp["depth"] * approach
        if (
            (relaxed or grasp["objectness"] >= MIN_OBJECTNESS)                # pred_decode's filter
            and not grasp["collides"]                                          # GraspNet's collision check
            and np.all(np.abs(local) < target["size"] / 2 + 0.01)          # on this object's footprint
            and grasp["center"][2] < table_z + target["height"] + 0.01
            and top_down > (0.0 if relaxed else TOP_DOWN_THRESH)           # from above
            and grasp["width"] <= MAX_OPENING                              # fits the gripper's opening
            and tips[2] > table_z + 0.006                                  # fingertips clear the table
        ):
            off_center = np.linalg.norm(grasp["center"][:2] - target["center"]) / diagonal
            rank = grasp["score"] + TOP_DOWN_WEIGHT * top_down - CENTER_WEIGHT * off_center
            selected.append({**grasp, "top_down": top_down, "rank": float(rank)})
    selected.sort(key=lambda grasp: -(grasp["score"] if relaxed else grasp["rank"]))
    return selected[:GRASPNET_TOP_K]


def grasp_to_tcp(grasp):
    """GraspNet frame (x approach, y closing) -> TCP frame (z approach, y closing).

    The fingers reach `depth` beyond the GraspNet center and FINGER_REACH beyond the TCP.
    A parallel gripper is symmetric, so the frame turned 180 deg about the approach is returned too.
    """
    G = grasp["rotation"]
    position = grasp["center"] + (grasp["depth"] - FINGER_REACH) * G[:, 0]
    poses = []
    for sign in (1, -1):
        T = np.eye(4)
        T[:3, :3] = np.column_stack((-sign * G[:, 2], sign * G[:, 1], G[:, 0]))
        T[:3, 3] = position
        poses.append(T)
    return poses


# ------------------------------------------------------------------ task

def make_pose(rotation, position):
    """4 x 4 homogeneous transform."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, position
    return T


def carry_pose(plan, xy, z):
    """TCP pose that holds the object's center over `xy`, with the TCP at height `z`.

    The object is carried by turning the base: the gripper, and the object with it, turns about
    the vertical by the base's turn from the object (angle theta) to `xy`. The TCP is placed so
    that the object's center (`offset` from the TCP at the grasp) lands on `xy`.
    """
    turn = Rotation.from_euler("z", np.arctan2(xy[1], xy[0]) - plan["theta"]).as_matrix()
    return make_pose(turn @ plan["T_grasp"][:3, :3], [*(np.asarray(xy) - turn[:2, :2] @ plan["offset"]), z])


def pick_contact_delay(sim, plan):
    """Simulated seconds until finger closure, following execute_pick's exact waypoint order."""
    dt = sim.model.opt.timestep

    def stepped(duration):
        return max(1, int(np.ceil(duration / dt))) * dt

    start = inspect_kinematics(sim)["q"]
    wait = plan.get("wait", 0.0)
    return (stepped(PICK_OPEN_TIME)
            + stepped(joint_move_duration(start, plan["lift"]))
            + stepped(joint_move_duration(plan["lift"], plan["pre"]))
            + (stepped(wait) if wait > 0 else 0.0)
            + stepped(joint_move_duration(plan["pre"], plan["grasp"], min_duration=0.6))
            + stepped(PICK_SETTLE_TIME) + stepped(PICK_CLOSE_TIME))


class PickIKError(RuntimeError):
    """Keep waypoint failure counts when moving-grasp planning tries another candidate."""

    STAGES = ("pre", "grasp", "lift", "center")

    def __init__(self, candidates, failures):
        self.failures = failures.copy()
        counts = ", ".join(f"{stage}={count}" for stage, count in failures.items())
        super().__init__(f"No reachable GraspNet grasp ({candidates} candidates). "
                         f"IK failures (orientation attempts): {counts}.")


def plan_pick(sim, target, grasps, table_z, container, obstacle_top, velocity_xy=None):
    """Predict grasp XY at finger closure, then reuse the existing TCP IK planner.

    A moving object may not be in reach yet when the arm could get there: the arm can then wait
    at the pre-grasp waypoint (downstream along the motion, for grasps from above) for up to
    INTERCEPT_HORIZON. Waits are tried earliest first, each over all grasps, best rank first.
    """
    velocity = np.zeros(2) if velocity_xy is None else np.asarray(velocity_xy)
    if np.linalg.norm(velocity) < 1e-9:
        return plan_pick_at_pose(sim, target, grasps, table_z, container, obstacle_top)

    failures = dict.fromkeys(PickIKError.STAGES, 0)
    ik_rejections = timing_rejections = reach_rejections = 0
    last_error = None
    for wait in np.arange(0.0, INTERCEPT_HORIZON, INTERCEPT_STEP):
        for grasp in grasps:
            grasp_time = grasp.get("observed_at")
            grasp_time = sim.time if grasp_time is None else grasp_time
            target_time = target.get("observed_at")
            target_time = grasp_time if target_time is None else target_time
            delay = 3.0 + wait   # initial timing guess; recomputed from the planned joint travel below
            for _ in range(12):
                contact_at = sim.time + delay
                shifted_grasp = {**grasp, "center": predict_xy(grasp["center"], velocity, grasp_time, contact_at)}
                shifted_target = {**target, "center": predict_xy(target["center"], velocity, target_time, contact_at)}
                if np.linalg.norm(shifted_grasp["center"][:2]) > PICK_REACH:
                    reach_rejections += 1   # out of reach at this closure time: no IK spent on it
                    break
                try:
                    plan = plan_pick_at_pose(sim, shifted_target, [shifted_grasp], table_z, container,
                                             obstacle_top, velocity_xy=velocity)
                except RuntimeError as error:
                    ik_rejections += 1
                    if isinstance(error, PickIKError):
                        for stage, count in error.failures.items():
                            failures[stage] += count
                    else:
                        last_error = str(error)
                    break
                plan["wait"] = float(wait)
                actual_delay = pick_contact_delay(sim, plan)
                if abs(actual_delay - delay) < 0.01:
                    plan.update(velocity_xy=velocity.copy(), contact_at=sim.time + actual_delay,
                                motion_shift=shifted_grasp["center"] - grasp["center"])
                    return plan
                # Damped timing updates avoid oscillating between two IK travel times.
                delay = (delay + actual_delay) / 2
            else:
                timing_rejections += 1   # IK succeeded, but the timing iterations did not converge
    counts = ", ".join(f"{stage}={count}" for stage, count in failures.items())
    detail = f" Last error: {last_error}" if last_error is not None else ""
    raise RuntimeError(f"No reachable, time-consistent moving grasp ({len(grasps)} candidates, "
                       f"waits up to {INTERCEPT_HORIZON:.0f} s). "
                       f"IK failures (orientation attempts): {counts}; "
                       f"rejected candidates: IK={ik_rejections}, timing={timing_rejections}, "
                       f"out of reach={reach_rejections}.{detail}")


def pregrasp_waypoint(T_grasp, velocity_xy=None):
    """From above, meet a moving object from downstream at the grasp height.

    Other grasps back off along their approach axis. GraspNet's rotation is preserved.
    """
    T_pre = T_grasp.copy()
    velocity = np.zeros(2) if velocity_xy is None else np.asarray(velocity_xy, dtype=float)
    speed = np.linalg.norm(velocity)
    if -T_grasp[2, 2] >= PREGRASP_FROM_ABOVE_COS and speed >= MOTION_NOISE_SPEED:
        T_pre[:2, 3] += PREGRASP_DISTANCE * velocity / speed
    else:
        T_pre[:3, 3] -= PREGRASP_DISTANCE * T_grasp[:3, 2]
    return T_pre


def plan_pick_at_pose(sim, target, grasps, table_z, container, obstacle_top, velocity_xy=None):
    """Joint goals to grasp the target with the best reachable GraspNet grasp and carry it over
    the container's center, where the release cell is chosen (see control and plan_release)."""
    theta = np.arctan2(target["center"][1], target["center"][0])
    center_xy = container["center_world"][:2]
    base_turn = np.arctan2(center_xy[1], center_xy[0]) - theta   # only to seed IK for the center pose
    reference = tcp_pose([*target["center"], 0.0], theta, 0.0)[:3, :3]   # straight down, facing the object
    # The object's footprint from depth (its four corners on the table), world.
    c, s = np.cos(target["yaw"]), np.sin(target["yaw"])
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = target["center"] + (signs * np.asarray(target["size"]) / 2) @ np.array([[c, -s], [s, c]]).T
    corners = np.c_[corners, np.full(4, table_z), np.ones(4)]

    failures = dict.fromkeys(PickIKError.STAGES, 0)

    def ik(T_goal, q_start, stage):
        try:
            return solve_ik(sim, T_goal, kin=inspect_kinematics(sim, q=q_start))
        except RuntimeError:
            failures[stage] += 1
            raise

    start = inspect_kinematics(sim)["q"]
    start[0] = theta
    for grasp in grasps:
        # Of the two symmetric finger orders, first try the one closer to the usual wrist roll.
        candidates = sorted(grasp_to_tcp(grasp), key=lambda T: np.linalg.norm(
            Rotation.from_matrix(reference.T @ T[:3, :3]).as_rotvec()))
        for T_grasp in candidates:
            hang = T_grasp[2, 3] - table_z   # the object's bottom hangs this far below the TCP
            carry_z = max(obstacle_top, container["rim_z"]) + hang + 0.04
            release_z = max(container["floor_z"] + hang + 0.015, container["rim_z"] + FINGER_REACH + 0.005)
            carry_z = max(carry_z, release_z + 0.03, T_grasp[2, 3] + 0.05)
            # How the object is held: its center relative to the TCP, and its footprint in the TCP
            # frame (rigid from the grasp on, so any later TCP pose places it).
            held = {"theta": theta, "T_grasp": T_grasp, "offset": target["center"] - T_grasp[:2, 3],
                    "footprint_tcp": np.linalg.solve(T_grasp, corners.T).T}
            try:
                T_pre = pregrasp_waypoint(T_grasp, velocity_xy)
                pre = ik(T_pre, start, "pre")
                grasp_q = ik(T_grasp, pre, "grasp")
                lift = ik(make_pose(T_grasp[:3, :3], [*T_grasp[:2, 3], carry_z]), grasp_q, "lift")
                seed = lift.copy()
                seed[0] += base_turn
                center = ik(carry_pose(held, center_xy, carry_z), seed, "center")   # over the container
            except RuntimeError:
                continue
            return {
                "pre": pre, "T_pre": T_pre, "grasp": grasp_q, "lift": lift, "center": center,
                "open": min(MAX_OPENING, grasp["width"] + 0.02),
                "tilt": float(np.arccos(np.clip(-T_grasp[2, 2], -1, 1))),
                "score": grasp["score"], "rank": grasp["rank"], "width": grasp["width"], "graspnet": grasp,
                "hang": hang, "carry_z": carry_z, "release_z": release_z, **held,
            }
    raise PickIKError(len(grasps), failures)


def plan_release(sim, plan, spots):
    """Joint goals to release the held object's center over the first reachable spot, starting
    from above the container's center (RELEASE_TRIES at most). Returns (above, place, spot)."""
    for spot in spots[:RELEASE_TRIES]:
        down = spot["pose"].copy()   # the TCP pose the cell was checked with, lowered to release
        down[2, 3] = plan["release_z"]
        try:
            above = solve_ik(sim, spot["pose"], kin=inspect_kinematics(sim, q=plan["center"]))
            place = solve_ik(sim, down, kin=inspect_kinematics(sim, q=above))
        except RuntimeError:
            continue
        return above, place, spot
    raise RuntimeError("No reachable release spot.")


def execute_pick(sim, plan, on_step=None):
    """Grasp, lift and carry over the container's center. Returns False if the object was not held."""
    command_gripper(sim, plan["open"], duration=PICK_OPEN_TIME, hold=0.0, on_step=on_step)
    # Start with an elevated transit pose before descending to the pre-grasp.
    move_to(sim, plan["lift"], on_step)
    move_to(sim, plan["pre"], on_step)
    if plan.get("wait", 0.0) > 0:   # a moving object not in reach yet: hold the waypoint until it comes
        move_joints(sim, plan["pre"], duration=sim.model.opt.timestep, on_step=on_step,
                    settling_time=plan["wait"] - sim.model.opt.timestep)
    move_to(sim, plan["grasp"], on_step, settle=PICK_SETTLE_TIME, min_duration=0.6)
    command_gripper(sim, 0.0, duration=PICK_CLOSE_TIME, hold=0.3, on_step=on_step)
    if gripper_opening(sim) < 0.004:   # fingers closed on nothing
        command_gripper(sim, plan["open"], duration=0.3, hold=0.0, on_step=on_step)
        move_to(sim, plan["pre"], on_step)
        move_to(sim, plan["lift"], on_step)
        return False
    move_to(sim, plan["lift"], on_step, min_duration=0.6)
    if gripper_opening(sim) < 0.004:   # slipped out while lifting
        return False
    move_to(sim, plan["center"], on_step, settle=0.2)
    return gripper_opening(sim) >= 0.004


def execute_release(sim, above, place, on_step=None):
    """From over the container's center: over the cell, down, open, back up."""
    move_to(sim, above, on_step)
    move_to(sim, place, on_step, settle=0.2, min_duration=0.6)
    command_gripper(sim, gripper_opening(sim) + 0.02, duration=0.3, hold=0.2, on_step=on_step)
    move_to(sim, above, on_step, min_duration=0.5)


def moved_xy(position, velocity_xy, from_time, to_time):
    """A position moved with the belt from one time to another (either direction); unchanged without times."""
    moved = np.asarray(position, float).copy()
    if from_time is not None and to_time is not None:
        moved[:2] += np.asarray(velocity_xy, float) * (to_time - from_time)
    return moved


def grasps_at(grasps, velocity_xy, at):
    """The grasps moved with the belt to time `at` (their depth may be older or newer), stamped `at`,
    so that they can be compared with an object perceived at that time and predicted from it."""
    if at is None or not np.any(np.asarray(velocity_xy, float)):
        return grasps
    return [{**grasp, "center": moved_xy(grasp["center"], velocity_xy, grasp.get("observed_at"), at),
             "observed_at": at if grasp.get("observed_at") is not None else None} for grasp in grasps]


_planning_latency = 2.0   # s, simulated: expected duration of plan_pick, learned from the last ones


def plan_pick_while_running(sim, target, scene, obstacle_top, on_step=None):
    """plan_pick in a worker thread while the belt keeps moving.

    The plan is made for the moment planning is expected to end (the arm holds still until then).
    If planning ends early, the arm holds until that moment; if it ends late, the lateness is taken
    from the plan's wait at the pre-grasp, so the closure stays at the planned time.
    """
    global _planning_latency
    moving = np.linalg.norm(scene.velocity_xy) >= MOTION_NOISE_SPEED
    start_at = sim.time + (_planning_latency if moving else 0.0)
    began = sim.time
    plan = compute_while_running(sim, lambda: plan_pick(
        frozen(sim, at=start_at), target, target["grasps"], scene.table_z, scene.container, obstacle_top,
        velocity_xy=scene.velocity_xy), on_step)
    _planning_latency = 0.5 * _planning_latency + 0.5 * max(0.2, sim.time - began)
    if not moving:
        return plan
    late = sim.time - start_at
    if late <= 0:
        hold_until(sim, start_at, on_step)
    elif late <= plan.get("wait", 0.0):
        plan["wait"] -= late
    else:
        absorbed = plan.get("wait", 0.0)
        plan["wait"] = 0.0
        print(f"Planning: {late:.2f} s later than expected, {late - absorbed:.2f} s not absorbed by the wait")
    return plan


def control(sim, scene, target, obstacle_top, on_step=None, state=None):
    """CONTROL: pick the target with its GraspNet grasps (found in PERCEPTION), carry it over the
    container's center, look into the container from there (head and wrist depth, the held
    object left out) and release it in the best free cell.
    Returns whether the object was released in the container."""
    kind = "candidates below the thresholds (best score first)" if target.get("relaxed") else "top-down candidates"
    print(f"GraspNet: {len(target['grasps'])} {kind} on the target")
    plan = plan_pick_while_running(sim, target, scene, obstacle_top, on_step)
    if "motion_shift" in plan:
        print(f"Interception: vx/vy {np.round(plan['velocity_xy'], 4)} m/s, "
              f"closure in {plan['contact_at'] - sim.time:.2f} s "
              f"(waiting {plan.get('wait', 0.0):.1f} s at the pre-grasp), "
              f"grasp shift {np.round(plan['motion_shift'][:2], 3)} m")
        final_direction = plan["T_grasp"][:2, 3] - plan["T_pre"][:2, 3]
        alignment = float(final_direction @ plan["velocity_xy"])
        direction = ("against motion; waypoint downstream" if alignment < -1e-9 else
                     "following motion; waypoint behind object" if alignment > 1e-9 else
                     "perpendicular to motion; backoff along approach axis")
        print(f"Pre-grasp: {direction} ({PREGRASP_DISTANCE * 1000:.0f} mm backoff)")
    chosen = plan["graspnet"]
    print(f"Object {np.round(target['center'], 3)} ({target['size'][0] * 1000:.0f} x {target['size'][1] * 1000:.0f} mm)"
          f"  grasp: score {plan['score']:.3f}, rank {plan['rank']:.2f}, width {plan['width'] * 1000:.0f} mm, "
          f"tilt {np.rad2deg(plan['tilt']):.0f} deg, center {np.round(chosen['center'], 3)}, "
          f"approach {np.round(chosen['rotation'][:, 0], 2)}, depth {chosen['depth'] * 1000:.0f} mm")
    if state is not None:
        state["grasp"] = {"T": plan["T_grasp"], "width": plan["width"], "graspnet": chosen}
    if not execute_pick(sim, plan, on_step):
        return False
    # Over the container's center: look into it with both cameras.
    container = scene.container
    tcp = inspect_kinematics(sim)["T_world_tcp"][:3, 3]
    points = np.concatenate([camera_points(sim, "head"), camera_points(sim, "wrist")])
    # The held object's center is over the container's center (plan_pick puts it there), not under the TCP.
    held = (container["center_world"][:2], np.linalg.norm(target["size"]) / 2 + 0.02, tcp[2] - plan["hang"] - 0.02)
    snapshot = frozen(sim)

    def plan_place():
        occupied = container_map(container, points, tcp, held)
        spots = release_spots(plan, container, occupied)
        try:
            return occupied, spots, plan_release(snapshot, plan, spots), None
        except RuntimeError as error:
            return occupied, spots, None, error

    occupied, spots, release, release_error = compute_while_running(sim, plan_place, on_step)
    if state is not None:
        # Drawn until the next pick: occupied squares, and the area the object may cover once released.
        c, s = np.cos(container["yaw"]), np.sin(container["yaw"])
        state["occupied"] = container["center_world"][:2] + occupied @ np.array([[c, -s], [s, c]]).T
        state["landing"] = landing_area(container, spots)
        state["release"] = None
    if release is not None:
        above, place, spot = release
    else:
        # Holding the object over the container: let it go there rather than keep it.
        print(f"Control: {release_error} Releasing over the container's center.")
        command_gripper(sim, gripper_opening(sim) + 0.02, duration=0.3, hold=0.2, on_step=on_step)
        return True
    free_cells = sum(candidate["free"] and candidate["cell"] for candidate in spots)
    free_spots = sum(candidate["free"] and not candidate["cell"] for candidate in spots)
    kind = ("a free cell" if spot["free"] and spot["cell"] else "a free spot between objects" if spot["free"]
            else "nothing free: the least occupied spot")
    print(f"  over the container's center: {len(occupied) * MAP_STEP ** 2 * 1e4:.0f} cm2 occupied, "
          f"{free_cells}/{sum(candidate['cell'] for candidate in spots)} cells free, "
          f"{free_spots} free spots in the 1 cm search; release at {np.round(spot['xy'], 3)} ({kind})")
    if state is not None:
        state["release"] = spot["footprint"]
    execute_release(sim, above, place, on_step)
    return True


def wrist_camera_mount(sim):
    """T_tcp_cam: the wrist depth camera's optical frame in the TCP frame, fixed by its mount.

    The camera sits 75 mm beside and 80 mm behind the TCP and looks along the approach axis,
    so tilting the gripper aims it.
    """
    data = mujoco.MjData(sim.model)
    data.qpos[:] = sim.data.qpos
    mujoco.mj_forward(sim.model, data)
    camera = sim.model.camera("wrist_depth").id
    T_cam = np.eye(4)
    T_cam[:3, :3] = data.cam_xmat[camera].reshape(3, 3) @ np.diag([1, -1, -1])   # MuJoCo -> optical axes
    T_cam[:3, 3] = data.cam_xpos[camera]
    wrist = sim.model.body("link6").id
    T_tcp = np.eye(4)
    T_tcp[:3, :3] = data.xmat[wrist].reshape(3, 3)
    T_tcp[:3, 3] = data.xpos[wrist] + T_tcp[:3, :3] @ TCP_OFFSET
    return np.linalg.solve(T_tcp, T_cam)


def look_at(position, target, roll=0.0):
    """Optical camera frame (x right, y down, z forward) at `position`, looking at `target`.

    roll 0 keeps the image upright (world down is image down); any roll sees the same points.
    """
    z = (target - position) / np.linalg.norm(target - position)
    down = np.array([0.0, 0.0, -1.0])
    y = down - (down @ z) * z
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack((np.cross(y, z), y, z)) @ Rotation.from_euler("z", roll).as_matrix()
    T[:3, 3] = position
    return T


def inspection_targets(container=None):
    """Scan directions outside the accepted container's angular footprint."""
    targets = np.asarray(INSPECTION_TARGETS)
    if container is None:
        return targets

    center = container["center_world"][:2]
    heading = np.arctan2(center[1], center[0])

    def relative_angles(points):
        angles = np.arctan2(points[:, 1], points[:, 0]) - heading
        return np.arctan2(np.sin(angles), np.cos(angles))

    # Exclude the container's angular footprint, plus a small margin.
    corners = container["outer_corners_world"][:, :2]
    half_width = np.max(np.abs(relative_angles(corners))) + np.deg2rad(5)
    return targets[np.abs(relative_angles(targets)) > half_width]


def inspect_area(sim, view_index, table_z, hint=None, on_step=None, container=None):
    """INSPECTION: tilt the gripper so the wrist camera looks across the table.

    The camera looks from VIEW_HEIGHT above the table, near the base, down at table points
    around the robot: first at the corners a partly seen container is missing (hint), then
    the serpentine scan (right to left, near and far). Once the container is accepted,
    skip its sector. Moving the arm away also uncovers what it hid from the head camera.
    """
    table_z = table_z or 0.0
    targets = []
    if container is None and hint is not None:
        targets += [corner[:2] for corner, support in zip(hint["outer_corners_world"], hint["corner_support"])
                    if support < MIN_CORNER_POINTS]
    targets += list(inspection_targets(container))
    if not targets:
        raise RuntimeError("No inspection directions remain outside the container.")
    target_xy = targets[view_index % len(targets)]
    azimuth = np.arctan2(target_xy[1], target_xy[0])
    position = np.array([*(VIEW_CAMERA_RADIUS * np.array([np.cos(azimuth), np.sin(azimuth)])), table_z + VIEW_HEIGHT])
    snapshot = frozen(sim)

    def solve_view():
        cam_to_tcp = np.linalg.inv(wrist_camera_mount(snapshot))
        seeds = [inspect_kinematics(snapshot)["q"], np.array([azimuth, 1.0, -1.0, 0.0, 0.8, 0.0])]
        for roll in VIEW_ROLLS:
            try:
                return solve_ik_seeded(snapshot, look_at(position, np.array([*target_xy, table_z]), roll) @ cam_to_tcp,
                                       seeds)
            except RuntimeError:
                continue
        raise RuntimeError(f"No reachable inspection view toward {np.round(target_xy, 3)}.")

    goal = compute_while_running(sim, solve_view, on_step)
    move_to(sim, goal, on_step, settle=0.2, min_duration=1.0)   # consecutive views are close


class TaskState(Enum):
    PERCEPTION = auto()
    INSPECTION = auto()
    CONTROL = auto()
    DONE = auto()
    FAILED = auto()


class PickPlaceFSM:
    """Own task progress; each action performs one state and returns the next state."""

    TERMINAL_STATES = (TaskState.DONE, TaskState.FAILED)

    def __init__(self, sim, on_step=None, state=None):
        self.sim = sim
        self.on_step = on_step
        self.state = {} if state is None else state   # shared with the viewer
        self.phase = TaskState.PERCEPTION
        self.scene = ScenePerception(None, None, [], [])
        self.placed = 0
        self.inspections = 0
        self.scan_views = 0   # views of the remaining area after the container is accepted
        self.errors = 0
        self.tallest = 0.0
        self.head_predicted = False
        self.failures = []
        self.grasp_history = []   # last GRASP_HISTORY predictions: the objects seen and the grasps predicted
        self.container_memory = {}
        self.container_confirmation = ContainerConfirmation()
        self.motion = BeltVelocityEstimator()
        self.state.update(history=[], message="")

    def step(self) -> TaskState:
        """Dispatch one state action. Actions return an explicit next state."""
        match self.phase:
            case TaskState.PERCEPTION:
                return self.perceive_scene()
            case TaskState.INSPECTION:
                return self.inspect_scene()
            case TaskState.CONTROL:
                return self.control_object()
            case TaskState.DONE | TaskState.FAILED:
                return self.phase
            case _:
                raise ValueError(f"Unsupported task state: {self.phase!r}")

    def perceive_scene(self) -> TaskState:
        """Fuse stationary views, update grasps, then decide whether to pick or inspect."""
        cameras = ("head", "wrist") if self.inspections else ("head",)
        seen = self._perceive(self.scene.table_z, self.scene.container, cameras)
        seen = self._observe_motion(seen, cameras)
        if seen.container is not None:
            self.container_memory.clear()   # accepted geometry is not fitted again
        if self.motion.moving:
            seen.grasps = []   # moving targets need current positions and current predictions
            self.head_predicted = False
        elif self.inspections:
            seen.objects, fresh_fallback = merge_inspection_objects(self.scene.objects, seen.objects)
            if fresh_fallback:
                seen.grasps = []   # old grasp poses belong to the discarded positions
                self.head_predicted = False   # retry head as well as wrist, even after an empty prediction
                print("Perception: no objects matched the previous view; refreshing detections and grasps")
            else:
                seen.grasps = self.scene.grasps
        self._update_grasps(seen)
        self.errors = 0
        self._publish_scene()

        if seen.container is not None and self._graspable_objects():
            self.state["message"] = ""
            return TaskState.CONTROL
        if seen.container is not None and not seen.objects and self._full_round():
            self.state["message"] = "No objects left on the table."
            return TaskState.DONE
        if self.sim.time_limit - self.sim.time <= CYCLE_TIME:
            self.state["message"] = ("Out of time while looking for "
                                     + ("a graspable object." if seen.container is not None else "the container."))
            return TaskState.FAILED
        return TaskState.INSPECTION

    def _perceive(self, table_z, container, cameras, frames=3):
        """perception: depth rendered now, geometry fitted in a worker while the simulation runs."""
        views = {camera: camera_points(self.sim, camera, frames) for camera in cameras}
        snapshot = frozen(self.sim)
        return compute_while_running(self.sim, lambda: perception(
            snapshot, table_z, container, cameras, frames, container_memory=self.container_memory,
            container_confirmation=self.container_confirmation, views=views), self.on_step)

    def _observe_motion(self, seen, cameras):
        """Estimate vx/vy from head depth; take a short baseline before the first prediction."""
        if seen.container is None:
            return seen   # container wall fragments must be masked before estimating object motion
        now = self.sim.time if seen.observed_at is None else seen.observed_at
        head_objects = head_motion_objects(seen.head_objects, seen.container)
        self.motion.update(head_objects, now)
        sampled = False
        if head_objects and not self.motion.ready:
            for _ in range(3):
                steps = int(np.ceil(MOTION_SAMPLE_INTERVAL / self.sim.model.opt.timestep))
                for _ in range(steps):
                    self.sim.step()
                    if self.on_step is not None:
                        self.on_step()
                points, observed_at = camera_points(self.sim, "head"), self.sim.time
                footprint = seen.container if seen.container is not None else seen.container_hint
                objects = compute_while_running(self.sim, lambda: perceive_objects(
                    points, seen.table_z, footprint, observed_at), self.on_step)
                self.motion.update(head_motion_objects(objects, seen.container), observed_at)
                sampled = True
                if self.motion.ready:
                    break
        if sampled:
            # Sampling advanced physics: refresh the object poses before running GraspNet.
            seen = self._perceive(seen.table_z, seen.container, cameras)
            if seen.container is not None:
                self.motion.update(head_motion_objects(seen.head_objects, seen.container), seen.observed_at)
        seen.velocity_xy = self.motion.velocity_xy.copy()
        self.state.update(velocity_xy=seen.velocity_xy.copy(), velocity_ready=self.motion.ready)
        if self.motion.ready:
            print(f"Head motion: vx {seen.velocity_xy[0]:+.4f}, vy {seen.velocity_xy[1]:+.4f} m/s")
        return seen

    def inspect_scene(self) -> TaskState:
        """Visit the next camera pose; count unreachable views so retries advance."""
        container = self.scene.container
        if not len(inspection_targets(container)):
            self.state["message"] = "No inspection directions remain outside the container."
            return TaskState.FAILED
        view_index = self.inspections if container is None else self.scan_views
        self.inspections += 1
        if container is not None:
            self.scan_views += 1
        inspect_area(self.sim, view_index, self.scene.table_z,
                     self.scene.container_hint, self.on_step, container=container)
        return TaskState.PERCEPTION

    def control_object(self) -> TaskState:
        """Try the least-failed graspable object, then discard potentially stale geometry."""
        if self.sim.time_limit - self.sim.time <= CYCLE_TIME:
            self.state["message"] = "Not enough simulation time left for another pick."
            return TaskState.FAILED
        target = min(self._graspable_objects(),
                     key=lambda item: (self._attempts(item), np.linalg.norm(item["center"])))
        self.tallest = max(self.tallest, max(item["height"] for item in self.scene.objects))
        try:
            success = control(self.sim, self.scene, target, self.scene.table_z + self.tallest,
                              self.on_step, self.state)
        except RuntimeError as error:
            print(f"Control: {error}")
            success = False
        if success:
            self.placed += 1
            self.inspections = 0
            self.scan_views = 0
            next_state = TaskState.PERCEPTION
        else:
            self.failures.append(target["center"].copy())
            next_state = TaskState.INSPECTION   # a new view also advances the simulation clock
        self.scene.objects, self.scene.grasps = [], []
        self.state.update(grasp=None, grasps=[])
        self.head_predicted = False
        return next_state

    def _update_grasps(self, scene):
        """Predict once per camera view; with no grasp passing the thresholds, take the best passing
        ones of the last GRASP_HISTORY predictions; relax the thresholds after failures or a full scan."""
        predicted = scene.container is not None and bool(scene.objects)
        new_grasps = []
        if predicted:
            cameras = (() if self.head_predicted else ("head",)) + (("wrist",) if self.inspections else ())
            captured = capture_grasp_views(self.sim, cameras)   # depth rendered now; GraspNet in a worker
            snapshot = frozen(self.sim)
            # The objects were perceived earlier, while the belt kept moving: crop GraspNet's cloud
            # around where they are at this capture.
            objects_now = [{**item, "center": moved_xy(item["center"], scene.velocity_xy,
                                                       item.get("observed_at"), snapshot.time)}
                           for item in scene.objects]
            new_grasps = compute_while_running(self.sim, lambda: predict_grasps(
                snapshot, scene.table_z, objects_now, scene.container, cameras, supports=scene.supports,
                captured=captured), self.on_step)
            scene.grasps = scene.grasps + new_grasps
            self.head_predicted = True
        self.scene = scene   # retain the previous scene if prediction raises before completion
        for item in scene.objects:
            # Grasps and the object compared at the same moment: the object's perception time.
            item["grasps"] = target_grasps(item, grasps_at(scene.grasps, scene.velocity_xy, item.get("observed_at")),
                                           scene.table_z)
            item["from_history"] = 0
            if not item["grasps"] and not self._attempts(item):
                item["grasps"], item["from_history"] = self._past_grasps(item, scene)
                if item["grasps"]:
                    print(f"Object at {np.round(item['center'], 3)}: no grasp passes the thresholds now; "
                          f"{len(item['grasps'])} passing ones from {item['from_history']} of the last "
                          f"{len(self.grasp_history)} predictions")
            item["relaxed"] = bool(self._attempts(item)) or (not item["grasps"] and self._full_round())
            if item["relaxed"]:
                item["grasps"] = target_grasps(item, grasps_at(scene.grasps, scene.velocity_xy, item.get("observed_at")),
                                               scene.table_z, relaxed=True)
        if predicted:
            print_grasps(scene.objects)
            seen = [{"center": item["center"].copy(), "observed_at": item.get("observed_at")} for item in scene.objects]
            self.grasp_history = (self.grasp_history + [{"objects": seen, "grasps": new_grasps}])[-GRASP_HISTORY:]

    def _past_grasps(self, item, scene):
        """The grasps on this object that passed the thresholds in the last GRASP_HISTORY predictions,
        best rank first. A past detection is this object if, moved with the belt's velocity to now,
        it lies within HISTORY_MATCH; its grasps are moved by the same offset as the object.
        Returns (grasps, number of past predictions that saw the object)."""
        now = item.get("observed_at")
        now = self.sim.time if now is None else now
        velocity = np.asarray(scene.velocity_xy, float)
        moved, rounds = [], 0
        for past in self.grasp_history:
            if not past["objects"] or not past["grasps"]:
                continue
            then = np.array([now if seen["observed_at"] is None else seen["observed_at"] for seen in past["objects"]])
            centers = np.array([seen["center"] for seen in past["objects"]])
            distance = np.linalg.norm(centers + velocity * (now - then)[:, None] - item["center"], axis=1)
            index = int(np.argmin(distance))
            if distance[index] > HISTORY_MATCH:
                continue
            rounds += 1
            shift = np.r_[item["center"] - centers[index], 0.0]   # the object's motion since then
            moved += [{**grasp, "center": grasp["center"] + shift, "observed_at": now} for grasp in past["grasps"]]
        return target_grasps(item, moved, scene.table_z), rounds

    def _publish_scene(self):
        """Expose perceived geometry for rendering without putting drawing code in the FSM."""
        scene, container = self.scene, self.scene.container
        occupied = np.empty((0, 2))
        if container is not None:
            c, s = np.cos(container["yaw"]), np.sin(container["yaw"])
            occupied = container["center_world"][:2] + scene.occupied @ np.array([[c, -s], [s, c]]).T
        self.state.update(table_z=scene.table_z, container=container, objects=scene.objects,
                          occupied=occupied,
                          grasps=sorted((grasp for item in scene.objects for grasp in item["grasps"]),
                                        key=lambda grasp: -grasp["rank"]))
        print(f"Perceived: container {'yes' if container is not None else 'no'}"
              + (f" (yaw {np.rad2deg(container['yaw']):.1f} deg, corners {container['corner_support']}, "
                 f"{len(scene.occupied) * MAP_STEP ** 2 * 1e4:.0f} cm2 occupied inside)"
                 if container is not None else "")
              + f"; {len(scene.objects)} objects, {len(self._graspable_objects())} with a GraspNet grasp")

    def _attempts(self, item):
        return sum(np.linalg.norm(item["center"] - xy) < 0.03 for xy in self.failures)

    def _full_round(self):
        count = self.inspections if self.scene.container is None else self.scan_views
        return count >= len(inspection_targets(self.scene.container))

    def _publish_phase(self):
        self.state.update(phase=self.phase.name, placed=self.placed)
        self.state["history"].append(self.phase.name)

    def _graspable_objects(self):
        return [item for item in self.scene.objects if item["grasps"]]

    def run(self):
        """Run until terminal; keep timeout, retry and viewer-interruption handling together."""
        load_graspnet()   # at the start, not at the first prediction: loading takes no simulated time
        while self.phase not in self.TERMINAL_STATES:
            self._publish_phase()
            print(f"State: {self.phase.name} ({self.placed} placed)")
            if self.on_step is not None:
                self.on_step()
            try:
                self.phase = self.step()
            except OutOfTime:
                self.state["message"] = "Simulation time limit reached."
                self.phase = TaskState.FAILED
            except RuntimeError as error:
                print(f"{self.phase.name}: {error}")
                self.state["message"] = str(error)
                self.errors += 1
                views = max(1, len(inspection_targets(self.scene.container)))
                self.phase = (TaskState.INSPECTION if self.errors < 2 * views
                              else TaskState.FAILED)
        self._publish_phase()
        print(f"State: {self.phase.name}; {self.placed} placed. {self.state['message']}")
        return self.state


def run(sim, on_step=None, state=None):
    """Public task entry point: run the pick-and-place FSM; optionally share progress with a viewer."""
    return PickPlaceFSM(sim, on_step=on_step, state=state).run()

# ------------------------------------------------------------------ viewer entry point (drawing lives in viewer_helpers.py)

def main():
    parser = argparse.ArgumentParser(description="Pick and place with GraspNet, in the MuJoCo viewer.")
    parser.add_argument("level", nargs="?", type=int, default=2, choices=(1, 2, 3),
                        help="1: still objects, tray; 2: still objects, box; 3: conveyor, tray (default 2)")
    parser.add_argument("scene", nargs="?", type=int, default=0, help="scene index within the level (default 0)")
    args = parser.parse_args()
    scenes = load_scenes(args.level)
    if not 0 <= args.scene < len(scenes):
        parser.error(f"level {args.level} has scenes 0 to {len(scenes) - 1}")
    print(f"Level {args.level}, scene {args.scene}")
    sim = Sim(scenes[args.scene])
    state = {}
    viewer_threads = []
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    previous_sigint = signal.signal(signal.SIGINT, request_stop)

    try:
        # Only join threads created by the viewer.
        threads_before = set(threading.enumerate())
        with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
            viewer_threads = list(
                set(threading.enumerate()) - threads_before
            )

            next_update = time.perf_counter()
            preview_layout = None
            next_camera_update = 0.0
            grasp_cache = {}   # draw_grasps: rebuild the capsules only when the grasps change
            release_cache = {}   # draw_release: the same, for the free landing area

            def project_head(points):
                return project_world(sim, points, "head_color")

            def update_viewer():
                nonlocal next_update, preview_layout, next_camera_update
                if stop_requested or not viewer.is_running():
                    raise KeyboardInterrupt

                viewer_helpers.draw_background(sim, viewer)
                viewer_helpers.draw_grasps(viewer, state, grasp_cache, limit=GRASPS_DRAWN)
                viewer_helpers.draw_release(
                    viewer, state, release_cache, map_step=MAP_STEP, place_step=PLACE_STEP)
                kin = inspect_kinematics(sim)
                viewer_helpers.draw_tcp_frame(viewer, kin)
                viewer.sync()

                viewport = viewer.viewport
                if viewport is None or not viewer.is_running():
                    raise KeyboardInterrupt
                layout = (viewport.left, viewport.bottom, viewport.width, viewport.height)
                if min(layout[2:]) > 80 and (
                    layout != preview_layout or time.perf_counter() >= next_camera_update
                ):
                    # Render at a modest rate; keep physics/control independent of image rate.
                    size = ((viewport.width - 30) // 2, min(300, viewport.height // 2))
                    head = viewer_helpers.annotate_head(
                        sim.color("head"), state, project_head, finger_reach=FINGER_REACH)
                    title = f"Head | {state.get('phase', 'PERCEPTION')} | objects, container map, release"
                    head_panel = viewer_helpers.camera_panel(head, title, size)
                    wrist_panel = viewer_helpers.camera_panel(sim.color("wrist"), "Wrist: live RGB", size)
                    left = viewport.left + 10
                    bottom = viewport.bottom + 10
                    viewer.set_images([
                        (mujoco.MjrRect(left, bottom, head_panel.shape[1], head_panel.shape[0]), head_panel),
                        (mujoco.MjrRect(left + size[0] + 10, bottom, wrist_panel.shape[1], wrist_panel.shape[0]), wrist_panel),
                    ])
                    next_camera_update = time.perf_counter() + 0.15
                    preview_layout = layout

                next_update += sim.model.opt.timestep
                remaining = next_update - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    next_update = time.perf_counter()

            run(sim, on_step=update_viewer, state=state)

            # Keep the final pose visible without advancing physics.
            while viewer.is_running() and not stop_requested:
                update_viewer()

    except KeyboardInterrupt:
        pass

    finally:
        try:
            for thread in viewer_threads:
                thread.join(timeout=5.0)
            sim.close()
        finally:
            signal.signal(signal.SIGINT, previous_sigint)


if __name__ == "__main__":
    main()
