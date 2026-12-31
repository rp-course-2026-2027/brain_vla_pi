"""Constrained DROID proposals for the one-cube MuJoCo scene."""
import numpy as np

from kinematics.droid_actions import MAX_JOINT_DELTA
from kinematics.inverse import solve_ik
from vla.contracts import EXTERIOR


class NoPath(Exception):
    """The proposed Cartesian path cannot be encoded as a valid DROID packet."""


def _encode(adapter, seed, poses, raw):
    """Encode tool targets through the same virtual Panda used for observations."""
    actions = np.zeros_like(raw)
    q = seed.astype(float)
    for i, (point, rotation, grip) in enumerate(poses):
        target = adapter.robot_pose_to_panda(point, rotation)
        ik = solve_ik(adapter.panda, *target, q_initial=q, damping=.002,
                      position_tolerance=5e-6, rotation_tolerance=5e-5)
        if not ik.success or np.max(np.abs(ik.q - q)) > MAX_JOINT_DELTA:
            raise NoPath(f"Cannot encode step {i}: {ik.reason}")
        actions[i, :7] = (ik.q - q) / MAX_JOINT_DELTA
        actions[i, 7] = grip
        q = ik.q
    return actions


def _motion(adapter, seed, action):
    """Model's local task-space displacement in the parallel base frames."""
    panda = adapter.panda
    proposed = np.clip(seed + action[:7] * MAX_JOINT_DELTA, panda.q_min, panda.q_max)
    return panda.forward(proposed)[0] - panda.forward(seed)[0]


def table_projection(adapter, controller, seed, raw, horizon):
    """Retain tangential motion and finger commands, freeze tilt and unload the pads."""
    point, rotation = adapter.robot.forward(controller.get_arm_targets())
    poses = []
    for row in raw[:horizon]:
        delta = _motion(adapter, seed, row)
        delta[:2] *= min(1., .004 / max(np.linalg.norm(delta[:2]), 1e-9))
        # Restore 8 mm clearance over the first two ticks. Never project down.
        delta[2] = .004 if len(poses) < 2 else np.clip(delta[2], 0., .004)
        point = point + delta
        poses.append((point, rotation, row[7]))
    return _encode(adapter, seed, poses, raw)


def _locate(ctrl, image):
    """Intersect the RGB centroids' camera rays with known height planes."""
    model = ctrl.model
    camera = ctrl.data.cam("external_rgb")
    fovy = model.cam("external_rgb").fovy[0]
    # The 320x240 exterior render is letterboxed in the square observation.
    center = (image.shape[0] - 1) / 2
    focal = image.shape[1] * .375 / np.tan(np.deg2rad(fovy / 2))
    table = model.geom("table")
    surface = table.pos[2] + table.size[2]
    r, g, b = image.astype(float).transpose(2, 0, 1)

    def xy(mask, z, label):
        y, x = np.nonzero(mask)
        if len(x) < 20:
            raise ValueError(f"Cannot locate {label} in exterior RGB")
        ray = camera.xmat.reshape(3, 3) @ [x.mean() - center, center - y.mean(), -focal]
        if ray[2] >= -1e-6:
            raise ValueError(f"Invalid ray for {label}")
        point = camera.xpos + ray * ((z - camera.xpos[2]) / ray[2])
        if np.any(abs(point[:2] - table.pos[:2]) > table.size[:2]):
            raise ValueError(f"{label} outside table")
        return point[:2]

    cube = xy((r > 90) & (r > 2*g) & (r > 2*b), surface + model.geom("red_cube").size[2], "cube")
    goal = xy((b > 90) & (b > 2*r) & (b > 1.5*g), surface + .001, "target")
    return cube, goal, surface


class VisualAssist:
    """Explicit task controller, not an autonomous policy evaluation.

    Localize once before occlusion. The controller supplies waypoints and grip
    timing; the model adjusts progress along the active segment.
    """
    def __init__(self):
        self.segments = None

    def plan(self, ctrl, adapter, obs, seed, raw, event):
        if self.segments is None:
            cube, goal, surface = _locate(ctrl, obs[EXTERIOR])
            start, self.rotation = adapter.robot.forward(ctrl.get_arm_targets())
            # Account for finger extension below pinch_site and loaded tracking error.
            low, high = surface + .057, surface + .125
            pick = np.r_[cube + [.003, 0], low]
            place = np.r_[goal, low]
            lift, retreat = np.r_[pick[:2], high], np.r_[goal, high]
            self.segments = [
                (16, "approach", start, pick, 0), (32, "close", pick, pick, 1),
                (48, "lift", pick, lift, 1), (72, "carry", lift, retreat, 1),
                (88, "lower", retreat, place, 1), (104, "open", place, place, 0),
                (120, "retreat", place, retreat, 0),
            ]
            event.update(cube_xy_m=cube.tolist(), target_xy_m=goal.tolist())

        tick = event["packet_index"] * event["horizon"]
        begin = 0
        for end, phase, src, dst, grip in self.segments:
            if tick < end:
                break
            begin = end
        event["assist_phase"] = phase
        poses = []
        direction = dst - src
        length = np.linalg.norm(direction)
        for i, row in enumerate(raw[:event["horizon"]]):
            fraction = (tick + i + 1 - begin) / (end - begin)
            if length > 0:
                along = _motion(adapter, seed, row) @ (direction / length)
                # The residual vanishes at both ends, keeping grasp and release precise.
                fraction += .08 * np.sin(np.pi * fraction) * np.tanh(along / .015)
            poses.append((src + fraction * direction, self.rotation, grip))
        return _encode(adapter, seed, poses, raw)
