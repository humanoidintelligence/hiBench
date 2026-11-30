"""The Isaac Lab side of :class:`~hibench.benchmarks.egobench.driver.EgoBenchRobot`.

The only module of the benchmark that imports Isaac Sim, Isaac Lab, torch and
``humanoid.tasks``. It builds the gym env the way EgoVLA's
``ik_agent_30hz.py`` does (one env, background on, placement randomised by
``randomize_idx``) and steps it with EgoVLA's ``ik_step``: differential IK
(left ``dls``, right ``pinv``) from a wrist-pose goal to arm joint targets, hand
joints set directly, legs and torso at 0. Everything it returns is numpy.

Isaac Sim allows one simulation app per process, started before any ``omni``
import; :func:`_app` starts it on first use (headless, cameras on) and keeps it
for the process. Only one env can exist at a time.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

import numpy as np

_APP: Any = None

_MISSING = (
    "The egobench benchmark needs Isaac Sim 4.2, Isaac Lab 1.2 and the humanoid.tasks "
    "extension; it has no extra: install them in their own environment as "
    "docs/benchmarks/egobench.md describes.")


def _app(device: str) -> Any:
    """Start the headless Isaac Sim app once per process."""
    global _APP
    if _APP is None:
        try:
            from omni.isaac.lab.app import AppLauncher
        except ImportError:
            try:  # Isaac Lab 2.x names, as the benchmark's own scripts alias them
                sys.modules["omni.isaac.lab"] = importlib.import_module("isaaclab")
                from isaaclab.app import AppLauncher
            except ImportError as exc:
                raise ImportError(_MISSING) from exc
        launcher = AppLauncher(headless=True, enable_cameras=True, device=device)
        _APP = launcher.app
    return _APP


def _np(t: Any) -> np.ndarray:
    return t.detach().cpu().numpy()


class IsaacBackend:
    """One ``Humanoid-<task>-v0`` env with ``num_envs=1``, for one background."""

    def __init__(self, robot: Any) -> None:
        _app(robot.device)
        if "omni.isaac.lab_tasks" not in sys.modules:
            try:
                importlib.import_module("omni.isaac.lab_tasks")
            except ImportError:
                try:
                    sys.modules["omni.isaac.lab_tasks"] = importlib.import_module(
                        "isaaclab_tasks")
                except ImportError as exc:
                    raise ImportError(_MISSING) from exc
        try:
            import gymnasium as gym
            import humanoid.tasks  # noqa: F401  (registers the Humanoid-* envs)
            import torch
        except ImportError as exc:
            raise ImportError(_MISSING) from exc
        from omni.isaac.lab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from omni.isaac.lab.utils.math import subtract_frame_transforms
        from omni.isaac.lab_tasks.utils import parse_env_cfg

        from hibench.benchmarks.egobench.tasks import gym_id

        self._torch = torch
        self._subtract = subtract_frame_transforms
        cfg = parse_env_cfg(gym_id(robot.task), device=robot.device, num_envs=1)
        # EgoVLA uses 60 s; longer here so a larger max_steps never hits the
        # env's own time-out reset mid-episode. It changes nothing else.
        cfg.episode_length_s = 3600
        cfg.randomize = True
        cfg.spawn_background = True
        cfg.room_idx = robot.room
        cfg.table_idx = robot.table
        self.env = gym.make(gym_id(robot.task), cfg=cfg)
        u = self.env.unwrapped
        self.u = u
        dev = u.robot.device
        self._dev = dev
        self._left_ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            num_envs=1, device=dev)
        self._right_ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="pinv"),
            num_envs=1, device=dev)
        c = u.cfg
        self._ids = {
            "left_arm": list(c.left_arm_cfg.joint_ids), "right_arm": list(c.right_arm_cfg.joint_ids),
            "left_hand": list(c.left_hand_cfg.joint_ids), "right_hand": list(c.right_hand_cfg.joint_ids),
        }
        self._order = (self._ids["left_arm"] + self._ids["right_arm"]
                       + self._ids["left_hand"] + self._ids["right_hand"])
        self._check_names(robot)
        self._action = torch.zeros((1, u.num_actions), device=dev)
        self._cameras = tuple(robot.camera_names)

    def _check_names(self, robot: Any) -> None:
        from hibench.benchmarks.egobench.driver import JOINTS

        names = [self.u.robot.joint_names[i] for i in self._order]
        if names != list(JOINTS):
            raise RuntimeError(f"H1 joint order differs from the driver's: {names}")

    # ------------------------------------------------------------------ steps

    def reset(self, randomize_idx: int) -> dict[str, Any]:
        self.u.cfg.randomize_idx = int(randomize_idx)
        obs, _ = self.env.reset()
        self._left_ik.reset()
        self._right_ik.reset()
        return self._convert(obs)

    def step_joints(self, target: np.ndarray) -> dict[str, Any]:
        """``target``: 38 joint positions, left arm, right arm, left hand, right hand."""
        self._action[:] = 0
        self._action[0, self._order] = self._torch.as_tensor(target, dtype=self._torch.float32,
                                                             device=self._dev)
        return self._step()

    def step_ik(self, left_goal: np.ndarray, right_goal: np.ndarray,
                hands: np.ndarray) -> dict[str, Any]:
        """Wrist goals ``[x, y, z, qw, qx, qy, qz]`` in the env frame; ``hands``: 24 joints."""
        torch, u = self._torch, self.u
        origin = u.scene.env_origins[0]
        root = u.robot.data.root_state_w[:, 0:7]
        jac = u.robot.root_physx_view.get_jacobians()
        joint_pos = u.robot.data.joint_pos
        out = {}
        for side, goal, ik in (("left", left_goal, self._left_ik), ("right", right_goal, self._right_ik)):
            arm_cfg = getattr(u.cfg, f"{side}_arm_cfg")
            ee_idx = getattr(u, f"{side}_ee_idx")
            ee_w = u.robot.data.body_state_w[:, arm_cfg.body_ids[0], 0:7]
            ee_pos_b, ee_quat_b = self._subtract(root[:, 0:3], root[:, 3:7], ee_w[:, 0:3], ee_w[:, 3:7])
            g = torch.as_tensor(np.asarray(goal, np.float32), device=self._dev).reshape(1, 7).clone()
            g[:, 0:3] += origin
            cmd = torch.zeros((1, 7), device=self._dev)
            cmd[:, 0:3], cmd[:, 3:7] = self._subtract(root[:, 0:3], root[:, 3:7], g[:, 0:3], g[:, 3:7])
            ik.set_command(cmd, ee_pos_b, ee_quat_b)
            # Fixed-base articulation: the Jacobian has no row for the root body.
            j = jac[:, ee_idx - 1, :, arm_cfg.joint_ids]
            out[side] = ik.compute(ee_pos_b, ee_quat_b, j, joint_pos[:, arm_cfg.joint_ids])
        self._action[:] = 0
        self._action[:, self._ids["left_arm"]] = out["left"]
        self._action[:, self._ids["right_arm"]] = out["right"]
        h = torch.as_tensor(np.asarray(hands, np.float32), device=self._dev)
        self._action[0, self._ids["left_hand"]] = h[:12]
        self._action[0, self._ids["right_hand"]] = h[12:]
        return self._step()

    def _step(self) -> dict[str, Any]:
        with self._torch.inference_mode():
            obs, _, _, _, _ = self.env.step(self._action)
        return self._convert(obs)

    # ---------------------------------------------------------- observation

    def _convert(self, obs: dict[str, Any]) -> dict[str, Any]:
        u = self.u
        root = _np(u.robot.data.root_state_w[0, 0:7]).astype(np.float64)
        root[:3] -= _np(u.scene.env_origins[0])
        images, depth = {}, {}
        if "main" in self._cameras:
            images["main"] = _np(obs["fixed_rgb"][0]).astype(np.uint8)
            depth["main"] = _np(obs["fixed_d"][0]).astype(np.float32).squeeze()
        if "left_eye" in self._cameras or "right_eye" in self._cameras:
            both = _np(obs["rgb"][0]).astype(np.uint8)  # left | right along the width
            half = both.shape[1] // 2
            images["left_eye"], images["right_eye"] = both[:, :half], both[:, half:]
        if "left_wrist" in self._cameras:
            images["left_wrist"] = _np(obs["left_hand_rgb"][0]).astype(np.uint8)
        if "right_wrist" in self._cameras:
            images["right_wrist"] = _np(obs["right_hand_rgb"][0]).astype(np.uint8)
        qpos, qvel = _np(obs["qpos"][0]), _np(obs["qvel"][0])
        flags = {k: float(_np(v).sum()) for k, v in obs.items() if "success" in k}
        return {
            "root_pose": root,
            "joint_pos": qpos[self._order],
            "joint_vel": qvel[self._order],
            "left_ee_pose": _np(obs["left_ee_pose"][0]),
            "right_ee_pose": _np(obs["right_ee_pose"][0]),
            "left_finger_tips": _np(obs["left_finger_tip_pos"][0]),
            "right_finger_tips": _np(obs["right_finger_tip_pos"][0]),
            "left_contact": float(_np(obs["left_hand_contact_force"]).max()),
            "right_contact": float(_np(obs["right_hand_contact_force"]).max()),
            "images": images,
            "depth": depth,
            "flags": flags,
        }

    def close(self) -> None:
        # Isaac Sim cannot start a second app in the process, so only the env goes.
        self.env.close()
