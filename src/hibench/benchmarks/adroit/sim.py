"""Gymnasium-Robotics Adroit v1 behind the small interface :class:`AdroitRobot` drives.

The only module of the suite that imports gymnasium / mujoco; the driver imports
it in ``connect()``. Tests substitute a fake with the same methods.

The env classes are built directly, not through ``gym.make``, so no ``TimeLimit``
or order checks wrap them: the step budget is the evaluator's. For
``protocol=dp3`` the model is compiled through ``MjSpec`` with DP3's cameras
added or moved (:data:`~.tables.DP3_CAMERAS`); cameras live in the worldbody, so
body, joint, site and actuator ids are those of the stock XML.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from hibench.benchmarks.adroit.tables import ENV_CLASSES, CameraPose


def _with_cameras(base: type, cameras: dict[str, CameraPose]) -> type:
    """``base`` with its model compiled from MjSpec, ``cameras`` added or moved."""
    import mujoco

    class WithCameras(base):  # type: ignore[misc, valid-type]
        def _initialize_simulation(self):
            spec = mujoco.MjSpec.from_file(self.fullpath)
            for name, pose in cameras.items():
                cam = spec.camera(name)
                if cam is None:
                    cam = spec.worldbody.add_camera(name=name)
                cam.pos = list(pose.pos)
                cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
                cam.quat = list(pose.quat)
                cam.fovy = pose.fovy
            model = spec.compile()
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
            return model, mujoco.MjData(model)

    WithCameras.__name__ = WithCameras.__qualname__ = f"{base.__name__}WithCameras"
    return WithCameras


class GymAdroit:
    """One Adroit v1 env: normalized actions in, the measures the protocols judge on out."""

    def __init__(self, task: str, cameras: dict[str, CameraPose] | None = None) -> None:
        import mujoco

        module, cls_name = ENV_CLASSES[task]
        cls = getattr(importlib.import_module(f"gymnasium_robotics.envs.adroit_hand.{module}"),
                      cls_name)
        if cameras:
            cls = _with_cameras(cls, cameras)
        self._mujoco = mujoco
        self.task = task
        self.env = cls(reward_type="dense")
        self.model = self.env.model
        self.data = self.env.data
        self.nu = int(self.model.nu)
        self.act_mean = np.asarray(self.env.act_mean, dtype=float).copy()
        self.act_rng = np.asarray(self.env.act_rng, dtype=float).copy()
        self._renderers: dict[tuple[int, int, bool], Any] = {}

    def reset(self, seed: int | None) -> None:
        self.env.reset(seed=seed)

    def step(self, action: np.ndarray) -> tuple[float, bool]:
        """One env step (``frame_skip`` 5 x 2 ms); returns the reward and Gymnasium's success."""
        _, reward, _, _, info = self.env.step(action)
        return float(reward), bool(info["success"])

    @property
    def qpos(self) -> np.ndarray:
        return self.data.qpos.copy()

    @property
    def qvel(self) -> np.ndarray:
        return self.data.qvel.copy()

    def state_obs(self) -> np.ndarray:
        """Gymnasium's state observation (the vector D4RL / DAPG policies take)."""
        return np.asarray(self.env._get_obs(), dtype=float)

    def pen_measures(self) -> tuple[float, float, float]:
        """Pen: distance to the goal ball, orientation similarity, pen height."""
        e, d = self.env, self.data
        obj_pos = d.xpos[e.obj_body_id]
        desired = d.site_xpos[e.eps_ball_site_id]
        orien = (d.site_xpos[e.obj_t_site_id] - d.site_xpos[e.obj_b_site_id]) / e.pen_length
        target = (d.site_xpos[e.tar_t_site_id] - d.site_xpos[e.tar_b_site_id]) / e.tar_length
        return (float(np.linalg.norm(obj_pos - desired)), float(np.dot(orien, target)),
                float(obj_pos[2]))

    def door_angle(self) -> float:
        return float(self.data.qpos[self.env.door_hinge_addrs])

    def render(self, camera: str, width: int, height: int, depth: bool):
        """RGB ``HxWx3 uint8`` (rows top to bottom) and, if asked, depth ``HxW float32`` (m)."""
        rgb = self._renderer(width, height, False)
        rgb.update_scene(self.data, camera=camera)
        image = rgb.render().copy()
        if not depth:
            return image, None
        dep = self._renderer(width, height, True)
        dep.update_scene(self.data, camera=camera)
        return image, dep.render().astype(np.float32)

    def _renderer(self, width: int, height: int, depth: bool):
        key = (width, height, depth)
        if key not in self._renderers:
            r = self._mujoco.Renderer(self.model, height=height, width=width)
            if depth:
                r.enable_depth_rendering()
            self._renderers[key] = r
        return self._renderers[key]

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
        self.env.close()


def make_sim(task: str, cameras: dict[str, CameraPose] | None) -> GymAdroit:
    return GymAdroit(task, cameras)
