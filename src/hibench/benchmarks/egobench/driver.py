"""EgoBench simulator driver: one Ego Humanoid Manipulation Benchmark scene as a hiRobot robot.

A Unitree H1 with two Inspire hands at a table, in Isaac Lab 1.2 / Isaac Sim 4.2
(``humanoid.tasks``, https://github.com/quincy-u/Ego_Humanoid_Manipulation_Benchmark).
The driver reproduces the environment side of EgoVLA's evaluation
(``human_plan/ego_bench_eval/ik_agent_30hz.py``):

* One scene per task and background (room and table textures are fixed when
  the scene is built). ``reset(seed)`` runs rollout ``seed`` of that
  background's schedule (:func:`~hibench.benchmarks.egobench.tasks.schedule`):
  it sets the env's ``randomize_idx`` (object placement), resets, then drives
  the arms (IK) and hands for 100 ticks toward the first frame of a
  demonstration (``init_poses.py``). Those ticks are not episode steps.
* Control is 30 Hz. ``CARTESIAN`` takes ``ee_targets["left_hand"]`` /
  ``["right_hand"]`` (the ``L_hand_base_link`` / ``R_hand_base_link`` pose,
  ``[x, y, z, qx, qy, qz, qw]`` in the robot base frame) and solves the arm
  joints by differential IK (left ``dls``, right ``pinv``, as EgoVLA); hand
  joints ride along by name (:attr:`direct_joints`). ``POSITION`` takes all
  38 arm and hand joints in embodiment order. Legs and torso are held at 0.
* ``ee_poses`` are in the base frame (the pelvis, fixed in this scene);
  ``base_position`` / ``base_orientation`` give the base in the environment
  frame, and ``extra`` carries what EgoVLA's policy reads in that frame
  (finger tips, wrist poses).
* ``images["main"]`` / ``depth["main"]`` is the head-height camera EgoVLA uses
  (1280x720, fx = fy = 488.67). The eye and wrist cameras are opt-in.
* ``success`` latches the env's ``success`` flag; ``subtasks`` holds the
  latest subtask flags (``reach_success``, ...; counts for multi-object tasks).

Isaac Sim, Isaac Lab and ``humanoid.tasks`` are imported in :meth:`connect`,
which starts the (headless) simulation app once per process.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from hirobot import (
    Action,
    Camera,
    CameraIntrinsics,
    ControlMode,
    Embodiment,
    EmbodimentKind,
    EndEffector,
    EndEffectorFrame,
    Joint,
    Observation,
    Robot,
    register_body,
)
from hirobot.core.stamps import Stamp

from hibench.benchmarks.egobench import init_poses
from hibench.benchmarks.egobench.tasks import WARMUP_STEPS, EpisodeSpec, schedule

CONTROL_HZ = 30

_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll",
        "wrist_pitch", "wrist_yaw")
_HAND = ("index_proximal", "index_intermediate", "middle_proximal", "middle_intermediate",
         "pinky_proximal", "pinky_intermediate", "ring_proximal", "ring_intermediate",
         "thumb_proximal_yaw", "thumb_proximal_pitch", "thumb_intermediate", "thumb_distal")
LEFT_ARM_JOINTS = tuple(f"left_{j}_joint" for j in _ARM)
RIGHT_ARM_JOINTS = tuple(f"right_{j}_joint" for j in _ARM)
#: Inspire joints in the order of ``H1_INSPIRE_*_HAND_CFG`` and of ``init_poses``.
LEFT_HAND_JOINTS = tuple(f"L_{j}_joint" for j in _HAND)
RIGHT_HAND_JOINTS = tuple(f"R_{j}_joint" for j in _HAND)
#: Embodiment joint order: left arm, right arm, left hand, right hand.
JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS

EE_NAMES = ("left_hand", "right_hand")
_EE_BODIES = {"left_hand": "L_hand_base_link", "right_hand": "R_hand_base_link"}

#: Main camera: 1280x720, focal length 8 mm, horizontal aperture 20.955 mm.
MAIN_INTRINSICS = CameraIntrinsics(width=1280, height=720, fx=488.6662, fy=488.6662,
                                   cx=640.0, cy=360.0)
#: Camera name -> (width, height). ``main`` also has depth.
CAMERAS = {"main": (1280, 720), "left_eye": (640, 360), "right_eye": (640, 360),
           "left_wrist": (1280, 720), "right_wrist": (1280, 720)}


def egobench_embodiment(cameras: Sequence[str] = ("main",)) -> Embodiment:
    """H1 arms and Inspire hands (38 joints), two hand end-effectors, the chosen cameras."""
    unknown = sorted(set(cameras) - set(CAMERAS))
    if unknown:
        raise ValueError(f"unknown EgoBench camera(s) {unknown}; one of {list(CAMERAS)}")
    return Embodiment(
        name="egobench-h1-inspire",
        kind=EmbodimentKind.HUMANOID,
        control_hz=CONTROL_HZ,
        joints=[Joint(name=n) for n in JOINTS],
        floating_base=False,
        end_effectors=[
            EndEffector(name="left_hand", joints=list(LEFT_HAND_JOINTS),
                        frame=EndEffectorFrame(body=_EE_BODIES["left_hand"])),
            EndEffector(name="right_hand", joints=list(RIGHT_HAND_JOINTS),
                        frame=EndEffectorFrame(body=_EE_BODIES["right_hand"])),
        ],
        cameras=[Camera(name=c, width=CAMERAS[c][0], height=CAMERAS[c][1], fps=CONTROL_HZ,
                        depth=c == "main",
                        intrinsics=MAIN_INTRINSICS if c == "main" else None)
                 for c in cameras],
    )


# ------------------------------------------------------------ quaternion math
# Isaac Lab quaternions are [w, x, y, z]; hiRobot's are [x, y, z, w].


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qconj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _qmul(_qmul(q, np.concatenate([[0.0], v])), _qconj(q))[1:]


def to_base(root: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Pose ``[x, y, z, qw, qx, qy, qz]`` in the env frame -> base frame (same layout)."""
    root, pose = np.asarray(root, np.float64), np.asarray(pose, np.float64)
    qr = _qconj(root[3:7])
    return np.concatenate([_rotate(qr, pose[:3] - root[:3]), _qmul(qr, pose[3:7])])


def to_env(root: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Pose ``[x, y, z, qw, qx, qy, qz]`` in the base frame -> env frame (same layout)."""
    root, pose = np.asarray(root, np.float64), np.asarray(pose, np.float64)
    return np.concatenate([root[:3] + _rotate(root[3:7], pose[:3]), _qmul(root[3:7], pose[3:7])])


def wxyz_to_xyzw(pose: np.ndarray) -> np.ndarray:
    return np.concatenate([pose[:3], pose[4:7], pose[3:4]])


def xyzw_to_wxyz(pose: np.ndarray) -> np.ndarray:
    return np.concatenate([pose[:3], pose[6:7], pose[3:6]])


# ------------------------------------------------------------------- robot


@register_body("egobench")
class EgoBenchRobot(Robot):
    """Drive one EgoBench task in one background through the Robot interface.

    Args:
        task: Task name, e.g. ``"Push-Box"`` (:data:`~.tasks.TASKS`).
        split: ``"seen"`` or ``"unseen"``: which schedule ``reset(seed)`` indexes.
        room: Room texture (1-5) of this scene.
        table: Table texture (1-5) of this scene.
        cameras: Cameras to render and return (``main`` by default).
        warmup_steps: Ticks toward the start pose after each reset (100).
        device: Torch device of the simulation (``cuda:0``).
        backend: Factory ``(robot) -> backend``; tests inject a fake one. The
            default builds :class:`~.isaac.IsaacBackend`.
    """

    simulated = True
    action_modes = (ControlMode.CARTESIAN, ControlMode.POSITION)
    direct_joints = LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS

    def __init__(
        self,
        embodiment: Embodiment | None = None,
        task: str = "Push-Box",
        split: str = "seen",
        room: int = 1,
        table: int = 1,
        cameras: Sequence[str] = ("main",),
        warmup_steps: int = WARMUP_STEPS,
        device: str = "cuda:0",
        backend: Any = None,
    ) -> None:
        from hibench.benchmarks.egobench.tasks import INSTRUCTIONS, SUBTASKS

        self.task = task
        self.split = split
        self.room, self.table = int(room), int(table)
        self._rollouts = [s for s in schedule(task, split) if (s.room, s.table) == (self.room, self.table)]
        if not self._rollouts:
            raise ValueError(f"room {room} / table {table} is not a {split!r} background")
        self.camera_names = tuple(cameras)
        self._embodiment = embodiment or egobench_embodiment(self.camera_names)
        self.warmup_steps = int(warmup_steps)
        self.device = device
        self.instruction = INSTRUCTIONS[task]
        self.subtask_names = SUBTASKS[task]
        self._backend_factory = backend
        self._sim: Any = None
        self._obs: dict[str, Any] | None = None
        self._ticks = 0
        self._seq = 0
        self._hand_targets = np.zeros(len(self.direct_joints))
        self.spec: EpisodeSpec | None = None
        self.subtasks: dict[str, float] = {}
        self.reward = 0.0
        self.success = False
        self.done = False

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    @property
    def rollouts(self) -> list[EpisodeSpec]:
        """This background's rollouts; ``reset(k)`` runs ``rollouts[k]``."""
        return list(self._rollouts)

    def now(self) -> float:
        """Simulated seconds since the last reset (warm-up ticks included)."""
        return self._ticks / CONTROL_HZ

    # ------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self._sim is not None:
            return
        if self._backend_factory is None:
            from hibench.benchmarks.egobench.isaac import IsaacBackend

            self._sim = IsaacBackend(self)
        else:
            self._sim = self._backend_factory(self)

    def disconnect(self) -> None:
        if self._sim is not None:
            self._sim.close()
            self._sim = None
        self._obs = None

    def reset(self, seed: int | None = None) -> None:
        """Run rollout ``seed`` of this background: placement, reset, warm-up ticks."""
        if self._sim is None:
            raise RuntimeError("EgoBenchRobot.connect() must be called before reset().")
        k = 0 if seed is None else int(seed)
        if not 0 <= k < len(self._rollouts):
            raise ValueError(f"seed {k} out of range: {len(self._rollouts)} rollouts in "
                             f"room {self.room} / table {self.table} ({self.split})")
        self.spec = self._rollouts[k]
        name = init_poses.INIT_EPISODES[self.task][self.spec.init_episode]
        left_dof, right_dof, left_ee, right_ee = init_poses.INIT_POSES[self.task][name]
        self._obs = self._sim.reset(self.spec.randomize_idx)
        self._ticks = 0
        self.reward, self.success, self.done = 0.0, False, False
        hands = np.concatenate([left_dof, right_dof])
        for _ in range(self.warmup_steps):
            # The demonstration poses are in the env frame, as EgoVLA sends them.
            self._obs = self._sim.step_ik(np.asarray(left_ee), np.asarray(right_ee), hands)
            self._ticks += 1
        self._hand_targets = hands.astype(np.float64)
        self._update_flags(latch=False)

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("EgoBenchRobot.reset() must be called before get_observation().")
        o = self._obs
        root = np.asarray(o["root_pose"], np.float64)  # env frame, [x, y, z, qw, qx, qy, qz]
        ee_env = {"left_hand": np.asarray(o["left_ee_pose"], np.float64),
                  "right_hand": np.asarray(o["right_ee_pose"], np.float64)}
        stamp = Stamp(self.now(), self._seq)
        return Observation(
            joint_pos=np.asarray(o["joint_pos"], np.float32),
            joint_vel=np.asarray(o["joint_vel"], np.float32),
            base_position=root[:3].astype(np.float32),
            base_orientation=wxyz_to_xyzw(root)[3:].astype(np.float32),
            ee_poses={n: wxyz_to_xyzw(to_base(root, p)).astype(np.float32)
                      for n, p in ee_env.items()},
            images={c: o["images"][c] for c in self.camera_names},
            depth={c: o["depth"][c] for c in self.camera_names if c in o.get("depth", {})},
            instruction=self.instruction,
            stamps={"body": stamp, **{c: stamp for c in self.camera_names}},
            extra={
                # What EgoVLA's policy reads, in the env frame (wxyz quaternions).
                "left_ee_pose_env": ee_env["left_hand"].astype(np.float32),
                "right_ee_pose_env": ee_env["right_hand"].astype(np.float32),
                "left_finger_tips": np.asarray(o["left_finger_tips"], np.float32),
                "right_finger_tips": np.asarray(o["right_finger_tips"], np.float32),
                "left_hand_contact_force": float(o.get("left_contact", 0.0)),
                "right_hand_contact_force": float(o.get("right_contact", 0.0)),
                "subtasks": dict(self.subtasks),
            },
        )

    # --------------------------------------------------------------- command

    def hold(self) -> None:
        """Hold the current arm and hand joint positions (one ``POSITION`` tick)."""
        obs = self.get_observation()
        self.send_action(Action(mode=ControlMode.POSITION, joint_target=obs.joint_pos.copy()))

    def _hands_from(self, action: Action) -> np.ndarray:
        hands = self._hand_targets.copy()
        if action.joint_names is not None:
            index = {n: i for i, n in enumerate(self.direct_joints)}
            target = np.asarray(action.joint_target, np.float64).reshape(-1)
            if target.shape[0] != len(action.joint_names):
                raise ValueError(f"joint_target has {target.shape[0]} values for "
                                 f"{len(action.joint_names)} joint_names")
            for name, value in zip(action.joint_names, target):
                hands[index[name]] = value
        return hands

    def _send_action(self, action: Action) -> None:
        """Step the sim one 30 Hz control tick."""
        if self._sim is None or self._obs is None:
            raise RuntimeError("EgoBenchRobot.reset() must be called before send_action().")
        if action.mode == ControlMode.POSITION:
            target = np.asarray(action.joint_target, np.float64).reshape(-1)
            if target.shape[0] != len(JOINTS):
                raise ValueError(f"POSITION takes {len(JOINTS)} joint targets "
                                 f"(arms then hands), got {target.shape[0]}")
            self._hand_targets = target[14:].copy()
            self._obs = self._sim.step_joints(target)
        elif action.mode == ControlMode.CARTESIAN:
            missing = [n for n in EE_NAMES if n not in action.ee_targets]
            if missing:
                raise ValueError(f"CARTESIAN needs ee_targets for both hands; missing {missing}")
            root = np.asarray(self._obs["root_pose"], np.float64)
            goals = []
            for n in EE_NAMES:
                pose = np.asarray(action.ee_targets[n], np.float64).reshape(-1)
                if pose.shape[0] != 7:
                    raise ValueError(f"ee_targets[{n!r}] has {pose.shape[0]} values, expected 7")
                goals.append(to_env(root, xyzw_to_wxyz(pose)))
            self._hand_targets = self._hands_from(action)
            self._obs = self._sim.step_ik(goals[0], goals[1], self._hand_targets)
        else:
            raise ValueError(f"EgoBench takes CARTESIAN or POSITION actions, got {action.mode}")
        self._ticks += 1
        self._update_flags(latch=True)

    def _idle_step(self) -> None:
        """One tick holding the current joint positions."""
        if self._sim is None or self._obs is None:
            return
        target = np.asarray(self._obs["joint_pos"], np.float64).copy()
        target[14:] = self._hand_targets
        self._obs = self._sim.step_joints(target)
        self._ticks += 1
        self._update_flags(latch=True)

    def _update_flags(self, latch: bool) -> None:
        self._seq += 1
        flags = self._obs.get("flags", {})
        self.subtasks = {k: float(flags[k]) for k in self.subtask_names if k in flags}
        now = bool(flags.get("success", 0))
        self.reward = float(now)
        if latch:
            self.success = self.success or now

