"""Predict contact and observation failures on independent MuJoCo state."""
from copy import copy

import mujoco

from kinematics.droid_actions import DT
from vla_mock.policy import panda_positions


class UnsafeStep(Exception):
    """The predicted step cannot be used for feedback."""


def substeps(tick, dt):
    # Keep one 15 Hz clock across packet boundaries, including short prefixes.
    return round((tick + 1) * DT / dt) - round(tick * DT / dt)


class Preview:
    def __init__(self, controller, adapter):
        self.ctrl = copy(controller)
        self.ctrl.data = copy(controller.data)
        self.adapter = adapter
        model = self.ctrl.model
        self.obstacles = {model.geom(name).id for name in ("table", "floor")}
        self.robot_root = model.body(adapter.robot.profile["base_body"]).id

    def _check_contacts(self):
        model = self.ctrl.model
        for contact in self.ctrl.data.contact:
            if contact.dist > 0:
                continue
            g1, g2 = contact.geom
            if g2 in self.obstacles:
                g1, g2 = g2, g1
            if g1 not in self.obstacles:
                continue
            body = model.geom_bodyid[g2]
            # Allow cube support, cube grasp and normal base/floor contact.
            if model.body_rootid[body] != self.robot_root:
                continue
            if body == self.robot_root and model.geom(g1).name == "floor":
                continue
            part = model.geom(g2).name or model.body(body).name
            raise UnsafeStep(f"collision: {part} / {model.geom(g1).name}")

    def advance(self, tick, seed):
        model, data = self.ctrl.model, self.ctrl.data
        for _ in range(substeps(tick, self.ctrl.timestep)):
            mujoco.mj_step(model, data)
            self._check_contacts()
        # As in TidyBotController.step, refresh the pose at the final qpos.
        mujoco.mj_forward(model, data)
        self._check_contacts()
        try:
            panda_positions(self.adapter, self.ctrl.get_arm_positions(), seed)
        except (RuntimeError, ValueError) as error:
            raise UnsafeStep(f"reverse_ik: {error}") from error
