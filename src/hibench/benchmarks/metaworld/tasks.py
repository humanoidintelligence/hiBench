"""The Meta-World MT50 task table: env name, instruction and difficulty bucket, in MT50 order.

Order is ``metaworld.env_dict.MT50_V3`` (Meta-World 3.1), which is also the
index ``gym.make_vec("Meta-World/MT50")`` gives each sub-env. Instructions and
buckets are from starVLA's ``examples/simBenchmarks/MetaWorld/eval_files/
eval_metaworld.py`` (MIT), with its five older slugs mapped to the v3 env names
(table generated from starVLA ``13d8ad4``). The buckets (28
easy, 11 medium, 6 hard, 5 very hard) are the split of Seo et al., "Masked World
Models for Visual Control" (CoRL 2022), used by every VLA paper reporting
Meta-World by difficulty; LeRobot and RLinf ship the same membership.

LeRobot's and RLinf's ``metaworld_config.json`` differ from starVLA's prompts in
one task: ``push-back-v3`` reads "Push the puck to a goal" there.

The table lets ``hibench tasks metaworld`` run without Meta-World installed.
"""

from __future__ import annotations

#: Difficulty buckets, in reporting order.
BUCKETS = ("easy", "medium", "hard", "very_hard")

#: ``(env_name, instruction, bucket)`` per task, ``task_id`` = position.
MT50_TASKS: tuple[tuple[str, str, str], ...] = (
    ("assembly-v3", "Pick up a nut and place it onto a peg", "hard"),
    ("basketball-v3", "Dunk the basketball into the basket", "medium"),
    ("bin-picking-v3", "Grasp the puck from one bin and place it into another bin", "medium"),
    ("box-close-v3", "Grasp the cover and close the box with it", "medium"),
    ("button-press-topdown-v3", "Press a button from the top", "easy"),
    ("button-press-topdown-wall-v3", "Bypass a wall and press a button from the top", "easy"),
    ("button-press-v3", "Press a button", "easy"),
    ("button-press-wall-v3", "Bypass a wall and press a button", "easy"),
    ("coffee-button-v3", "Push a button on the coffee machine", "easy"),
    ("coffee-pull-v3", "Pull a mug from a coffee machine", "medium"),
    ("coffee-push-v3", "Push a mug under a coffee machine", "medium"),
    ("dial-turn-v3", "Rotate a dial 180 degrees", "easy"),
    ("disassemble-v3", "Pick a nut out of a peg", "very_hard"),
    ("door-close-v3", "Close a door with a revolving joint", "easy"),
    ("door-lock-v3", "Lock the door by rotating the lock clockwise", "easy"),
    ("door-open-v3", "Open a door with a revolving joint", "easy"),
    ("door-unlock-v3", "Unlock the door by rotating the lock counter-clockwise", "easy"),
    ("hand-insert-v3", "Insert the gripper into a hole", "hard"),
    ("drawer-close-v3", "Push and close a drawer", "easy"),
    ("drawer-open-v3", "Open a drawer", "easy"),
    ("faucet-open-v3", "Rotate the faucet counter-clockwise", "easy"),
    ("faucet-close-v3", "Rotate the faucet clockwise", "easy"),
    ("hammer-v3", "Hammer a screw on the wall", "medium"),
    ("handle-press-side-v3", "Press a handle down sideways", "easy"),
    ("handle-press-v3", "Press a handle down", "easy"),
    ("handle-pull-side-v3", "Pull a handle up sideways", "easy"),
    ("handle-pull-v3", "Pull a handle up", "easy"),
    ("lever-pull-v3", "Pull a lever down 90 degrees", "easy"),
    ("pick-place-wall-v3", "Pick a puck, bypass a wall and place the puck", "very_hard"),
    ("pick-out-of-hole-v3", "Pick up a puck from a hole", "hard"),
    ("pick-place-v3", "Pick and place a puck to a goal", "hard"),
    ("plate-slide-v3", "Slide a plate into a cabinet", "easy"),
    ("plate-slide-side-v3", "Slide a plate into a cabinet sideways", "easy"),
    ("plate-slide-back-v3", "Get a plate from the cabinet", "easy"),
    ("plate-slide-back-side-v3", "Get a plate from the cabinet sideways", "easy"),
    ("peg-insert-side-v3", "Insert a peg sideways", "medium"),
    ("peg-unplug-side-v3", "Unplug a peg sideways", "easy"),
    ("soccer-v3", "Kick a soccer into the goal", "medium"),
    ("stick-push-v3", "Grasp a stick and push a box using the stick", "very_hard"),
    ("stick-pull-v3", "Grasp a stick and pull a box with the stick", "very_hard"),
    ("push-v3", "Push the puck to a goal", "hard"),
    ("push-wall-v3", "Bypass a wall and push a puck to a goal", "medium"),
    ("push-back-v3", "Push the puck back to a goal", "hard"),
    ("reach-v3", "Reach a goal position", "easy"),
    ("reach-wall-v3", "Bypass a wall and reach a goal", "easy"),
    ("shelf-place-v3", "Pick and place a puck onto a shelf", "very_hard"),
    ("sweep-into-v3", "Sweep a puck into a hole", "medium"),
    ("sweep-v3", "Sweep a puck off the table", "medium"),
    ("window-open-v3", "Push and open a window", "easy"),
    ("window-close-v3", "Push and close a window", "easy"),
)
