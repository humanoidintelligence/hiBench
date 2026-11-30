"""The 12 SIMPLE G1 whole-body Teleop tasks (SONIC lower body), from SIMPLE 5d6c6a8.

Kept here so ``hibench tasks simple`` works without SIMPLE. Values are read from
``src/simple/tasks/<uid>.py`` and the registration order of ``src/simple/envs/__init__.py``:

* ``max_steps``: ``metadata["max_episode_steps"]``, which the upstream eval uses as its
  ``TimeLimit``. CloseDoor's metadata lists the key twice (1000, then 450); the later
  value is the one Python keeps, so its budget is 450.
* ``success``: the reward threshold ``check_success`` compares against when the eval
  CLI passes no ``--success-criteria`` (each task's own value: the ``metadata`` entry,
  or the constructor default 0.9 for tasks that read ``self.success_criteria``).
* ``instruction``: the template; SIMPLE fills ``{}`` with the episode's target object.

The 5 ``*MP-v0`` tasks (AMO lower body, ``cli/eval.py``) are not included: their
action format differs.
"""

from __future__ import annotations

from typing import NamedTuple


class SimpleTask(NamedTuple):
    env_id: str
    max_steps: int
    success: float
    instruction: str


TASKS: list[SimpleTask] = [
    SimpleTask("G1WholebodyXMovePickTeleop-v0", 800, 0.9,
               "move forward to pick up the {}"),
    SimpleTask("G1WholebodyPickAndPlaceAndHugContainerTeleop-v0", 1000, 0.9,
               " pick up the {} from table1,hug the container,walk to table2,"
               "and place  on table2."),
    SimpleTask("G1WholebodyLocomotionPickBetweenTablesTeleop-v0", 1200, 0.4,
               " pick up the {} from table1,locomotion to table2,and place  on table2."),
    SimpleTask("G1WholebodyHandoverTeleop-v0", 800, 0.9,
               "Hand over {} from right hand to left hand and place it on the container."),
    SimpleTask("G1WholebodyCloseDoorTeleop-v0", 450, 0.5,
               "move forward to the door and close it"),
    SimpleTask("G1WholebodyOpenOvenTeleop-v0", 1000, 0.5,
               "move forward to the oven and open it"),
    SimpleTask("G1WholebodyOpenFaucetTeleop-v0", 1000, 0.2, "turn the faucet"),
    SimpleTask("G1WholebodyPushOfficeChairTeleop-v0", 800, 0.9,
               "move forward to the office chair and push it to the table"),
    SimpleTask("G1WholebodyOpenTrashCanTeleop-v0", 800, 0.9,
               "move forward to the trash can and open it"),
    SimpleTask("G1WholebodyBendHandoverTeleop-v0", 800, 0.6,
               "bend the robot and pick up the {}, then place it on the container."),
    SimpleTask("G1WholebodyBendPickAndPlaceTeleop-v0", 800, 0.2,
               "bend to grasp the {} and drop it in the basket."),
    SimpleTask("G1WholebodyBendPickTeleop-v0", 800, 0.8,
               "bend the robot and pick up the {}"),
]

#: Domain-randomisation levels of the eval data (``USC-PSI-Lab/SIMPLE-eval``).
LEVELS = ("dr-level-0", "dr-level-1", "dr-level-2", "dr-level-hard")

#: Episodes per task and level in the eval data.
EPISODES = 10
