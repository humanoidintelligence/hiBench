"""The 24 RoboCasa GR-1 tabletop tasks, so ``hibench tasks robocasa`` works without RoboCasa.

The list is NVIDIA's GR00T evaluation set, in the order of
robocasa-gr1-tabletop-tasks' README ("Here is a full list of 24 tabletop task
names") and of the old hiRobot ``scripts/robocasa_gr1_tasks.txt``. The gym id of
a task is ``gr1_unified/<name>_GR1ArmsAndWaistFourierHands_Env``.

``instruction`` is the scene's ``ep_meta["lang"]``. For the six ``PnP*Close``
tasks it is the same in every episode. The posttrain tasks draw the object per
episode (croissant, tomato, can, ...), so their entry is a template with
``<object>``; the episode's own sentence is in ``Observation.instruction``.
Probed from robocasa 74fbc43.
"""

from __future__ import annotations

#: Suffix of every gym id: the GR-1 with arms, waist and Fourier hands.
ROBOT_SUFFIX = "_GR1ArmsAndWaistFourierHands_Env"

#: Gym namespace the GR00T eval uses for these tasks.
ENV_PREFIX = "gr1_unified/"

#: (name, category, instruction). ``pnp_close``: pick, place into an articulated
#: fixture and close it. ``posttrain``: the 18 PosttrainPnPNovel* source -> target
#: pick-and-place tasks (split A).
TASKS: list[tuple[str, str, str]] = [
    ("PnPBottleToCabinetClose", "pnp_close",
     "pick up the bottled water, place it into the cabinet and close the cabinet"),
    ("PnPCanToDrawerClose", "pnp_close",
     "pick up the can, place it into the drawer and close the drawer"),
    ("PnPCupToDrawerClose", "pnp_close",
     "pick up the cup, place it into the drawer and close the drawer"),
    ("PnPMilkToMicrowaveClose", "pnp_close",
     "pick up the milk, place it into the microwave and close the microwave"),
    ("PnPPotatoToMicrowaveClose", "pnp_close",
     "pick up the potato, place it into the microwave and close the microwave"),
    ("PnPWineToCabinetClose", "pnp_close",
     "pick up the wine, place it into the cabinet and close the cabinet"),
]

_POSTTRAIN = [
    ("Cuttingboard", "cutting board", "Basket", "basket"),
    ("Cuttingboard", "cutting board", "Cardboardbox", "cardboard box"),
    ("Cuttingboard", "cutting board", "Pan", "pan"),
    ("Cuttingboard", "cutting board", "Pot", "pot"),
    ("Cuttingboard", "cutting board", "Tieredbasket", "tiered basket"),
    ("Placemat", "placemat", "Basket", "basket"),
    ("Placemat", "placemat", "Bowl", "bowl"),
    ("Placemat", "placemat", "Plate", "plate"),
    ("Placemat", "placemat", "Tieredshelf", "tiered shelf"),
    ("Plate", "plate", "Bowl", "bowl"),
    ("Plate", "plate", "Cardboardbox", "cardboard box"),
    ("Plate", "plate", "Pan", "pan"),
    ("Plate", "plate", "Plate", "plate"),
    ("Tray", "tray", "Cardboardbox", "cardboard box"),
    ("Tray", "tray", "Plate", "plate"),
    ("Tray", "tray", "Pot", "pot"),
    ("Tray", "tray", "Tieredbasket", "tiered basket"),
    ("Tray", "tray", "Tieredshelf", "tiered shelf"),
]

TASKS += [
    (f"PosttrainPnPNovelFrom{src}To{dst}SplitA", "posttrain",
     f"pick the <object> from the {src_text} and place it in the {dst_text}")
    for src, src_text, dst, dst_text in _POSTTRAIN
]


def env_id(name: str) -> str:
    """Gym id of task ``name``."""
    return f"{ENV_PREFIX}{name}{ROBOT_SUFFIX}"
