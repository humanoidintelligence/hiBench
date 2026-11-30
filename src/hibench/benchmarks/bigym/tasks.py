"""The 20 BiGym 2.0 benchmark tasks: name, budget, torso-pitch slot and instruction.

From BiGym2 ``db8c137``:

* names and order: the ``data_derived=True`` entries of ``bigym/loco/tasks.py``
  ``TASKS`` (the tasks with 60 published demonstrations; the other 20 registered
  tasks keep placeholder budgets from the original BiGym);
* budget: ``TaskSpec.episode_length`` in env steps, divided by
  ``demo_down_sample_rate`` (10) for 50 Hz control steps;
* pitch: ``False`` for the six tasks registered with ``NO_PITCH`` (recorded
  before the torso-pitch command existed), ``True`` for the rest;
* instruction: ``bigym/loco/demos/task_instructions.yaml``, the sentence BiGym
  stamps into its LeRobot exports.
"""

from __future__ import annotations

#: ``(name, control steps, pitch slot, instruction)``.
TASKS: tuple[tuple[str, int, bool, str], ...] = (
    ("reach_target_multi_modal", 700, False, "Reach the target with either wrist."),
    ("reach_target_single", 900, False, "Reach the target with the left wrist."),
    ("reach_target_dual", 700, False, "Reach the two targets, one with each wrist."),
    ("stack_blocks", 8750, True,
     "Move blocks across the table and stack them in the target area."),
    ("move_plate", 1700, False, "Move the plate between two draining racks."),
    ("move_two_plates", 2300, True,
     "Move two plates simultaneously from one draining rack to the other."),
    ("flip_cup", 1850, True, "Flip the upside-down cup to an upright position."),
    ("flip_cutlery", 1950, True, "Take the cutlery from the holder, flip it, and place it back."),
    ("dishwasher_close", 4650, True,
     "Push back all trays and close the door of the dishwasher."),
    ("dishwasher_load_cups", 2000, True,
     "Move the cups from the table into the dishwasher's upper tray."),
    ("dishwasher_load_cutlery", 2650, True,
     "Move the cutlery from the holder on the table into the dishwasher's cutlery basket."),
    ("dishwasher_load_plates", 3150, True,
     "Move the plates from the rack into the dishwasher's lower tray."),
    ("drawer_top_open", 1350, False, "Open the top drawer of the kitchen cabinet."),
    ("drawer_top_close", 850, False, "Close the top drawer of the kitchen cabinet."),
    ("wall_cupboard_open", 1450, True, "Open the doors of the wall cabinet."),
    ("wall_cupboard_close", 1700, True, "Close the doors of the wall cabinet."),
    ("put_cups", 3000, True,
     "Pick up the cups from the table and put them into the closed wall cabinet."),
    ("pick_box", 4400, True,
     "Pick up the box from the side table and place it on the counter."),
    ("saucepan_to_hob", 4650, True,
     "Take the saucepan from the closed cabinet and place it on the hob."),
    ("sandwich_remove", 3150, True, "Remove the sandwich from the frying pan."),
)
