"""EgoBench task table and episode schedule, as EgoVLA evaluates it.

Sources: EgoVLA ``09645b9`` (MIT), ``human_plan/ego_bench_eval/ik_agent_30hz.py``
(seeds, object placements, warm-up), ``utils.py`` (step budgets), ``batch_script_30hz_h5*.py``
(backgrounds, episodes, repeats), ``dataset_preprocessing/otv_isaaclab/utils.py``
(``LANGUAGE_MAPPING``, the instructions the model was trained on, typos kept); the
EgoVLA paper (arXiv 2507.12440, section 5) for the seen / unseen splits.
"""

from __future__ import annotations

import random
from typing import NamedTuple

#: The 12 tasks in the paper's order: 7 short-horizon, then 5 long-horizon.
SHORT_HORIZON = ("Push-Box", "Flip-Mug", "Pour-Balls", "Close-Drawer", "Open-Drawer",
                 "Open-Laptop", "Stack-Can")
LONG_HORIZON = ("Sort-Cans", "Insert-Cans", "Unload-Cans", "Insert-And-Unload-Cans",
                "Stack-Can-Into-Drawer")
TASKS = SHORT_HORIZON + LONG_HORIZON

#: Instruction per task (EgoVLA ``LANGUAGE_MAPPING``, verbatim).
INSTRUCTIONS = {
    "Push-Box": "push box to the marker",
    "Flip-Mug": "Flip the mug",
    "Pour-Balls": "pour balls in cup into bowl",
    "Close-Drawer": "Close the opened drawer",
    "Open-Drawer": "Open the closed drawer",
    "Open-Laptop": "open the laptop",
    "Stack-Can": "put can on the saucer",
    "Sort-Cans": "Put sprite cans to the left box, and orange cans to the right box",
    "Insert-Cans": "Insert cans into the boxes",
    "Unload-Cans": "unload the right cans and then unload the left cans",
    "Insert-And-Unload-Cans": ("Insert the left can into the slot and insert the right can "
                               "into the slot, unload the left cans andd then unload the "
                               "right cans"),
    "Stack-Can-Into-Drawer": "Open the drawer, and Put can on the saucer",
}

#: Policy steps per episode after the warm-up (EgoVLA ``TASK_MAX_HORIZON``).
MAX_STEPS = {
    "Push-Box": 400, "Flip-Mug": 400, "Pour-Balls": 400, "Close-Drawer": 400,
    "Open-Drawer": 400, "Open-Laptop": 300, "Stack-Can": 300, "Sort-Cans": 900,
    "Insert-Cans": 500, "Unload-Cans": 500, "Insert-And-Unload-Cans": 900,
    "Stack-Can-Into-Drawer": 400,
}

#: Seed of the object-placement shuffle per task (EgoVLA ``seed_map``).
PLACEMENT_SEED = {
    "Pour-Balls": 0, "Sort-Cans": 1, "Insert-Cans": 2, "Unload-Cans": 3,
    "Insert-And-Unload-Cans": 4, "Push-Box": 5, "Open-Drawer": 6, "Close-Drawer": 7,
    "Open-Laptop": 8, "Flip-Mug": 9, "Stack-Can": 10, "Stack-Can-Into-Drawer": 11,
}

#: Subtask flags each task reports besides ``success`` (keys of the env's observation).
#: Count flags (cans, balls) hold how many objects meet the condition.
SUBTASKS = {
    "Push-Box": ("reach_success",),
    "Flip-Mug": ("reach_success",),
    "Pour-Balls": ("reach_bottle_success", "lift_success"),
    "Close-Drawer": ("reach_success", "move_door_success"),
    "Open-Drawer": ("reach_success", "move_door_success"),
    "Open-Laptop": ("move_lid_success",),
    "Stack-Can": ("place_success",),
    "Sort-Cans": ("reach_success", "lift_success", "sort_success"),
    "Insert-Cans": ("reach_success", "lift_success", "insert_success"),
    "Unload-Cans": ("reach_success", "lift_success", "unload_success"),
    "Insert-And-Unload-Cans": ("reach_success", "lift_success", "insert_success",
                               "unload_success"),
    "Stack-Can-Into-Drawer": ("reach_drawer_success", "reach_can_success", "lift_success"),
}

#: Rooms and tables (1-5 each). Demonstrations used rooms 1-3 with table 1.
SEEN_BACKGROUNDS = ((1, 1), (2, 1), (3, 1))
UNSEEN_BACKGROUNDS = tuple((r, t) for r in range(1, 6) for t in range(1, 6)
                           if (r, t) not in SEEN_BACKGROUNDS)

#: Per split: backgrounds, init episodes per background, repeats of each.
#: Seen: 3 x 3 x 3 = 27 rollouts per task; unseen: 22 x 3 x 1 = 66.
SPLITS = {
    "seen": (SEEN_BACKGROUNDS, 3, 3),
    "unseen": (UNSEEN_BACKGROUNDS, 3, 1),
}

#: Arm-and-hand ticks toward the demonstration's first frame before each episode.
WARMUP_STEPS = 100


def gym_id(task: str) -> str:
    """The Isaac Lab environment id, e.g. ``Humanoid-Push-Box-v0``."""
    return f"Humanoid-{task}-v0"


class EpisodeSpec(NamedTuple):
    """One rollout of the schedule.

    Attributes:
        room: Room texture (1-5).
        table: Table texture (1-5).
        init_episode: Index into ``init_poses.INIT_EPISODES[task]``: the
            demonstration whose first frame the arms and hands start from.
        repeat: Repeat of that start within the background (0-based).
        randomize_idx: The env's ``randomize_idx`` (object placement).
    """

    room: int
    table: int
    init_episode: int
    repeat: int
    randomize_idx: int


def schedule(task: str, split: str) -> list[EpisodeSpec]:
    """Every rollout of ``task`` in ``split``, in EgoVLA's order.

    EgoVLA runs one process per background. It shuffles ``range(10000)`` with
    ``random.seed(PLACEMENT_SEED[task])`` and, for room ``r`` and table ``t``,
    starts at index ``100 + (5r + t) * episodes * repeats`` (the first 100
    placements were for training), adding 1 before each reset.
    """
    if task not in PLACEMENT_SEED:
        raise ValueError(f"unknown EgoBench task {task!r}; one of {list(TASKS)}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; one of {sorted(SPLITS)}")
    rng = random.Random(PLACEMENT_SEED[task])
    placements = list(range(10000))
    rng.shuffle(placements)
    backgrounds, episodes, repeats = SPLITS[split]
    out = []
    for room, table in backgrounds:
        idx = 100 + (room * 5 + table) * episodes * repeats
        for ep in range(episodes):
            for rep in range(repeats):
                idx += 1
                out.append(EpisodeSpec(room, table, ep, rep, placements[idx]))
    return out
