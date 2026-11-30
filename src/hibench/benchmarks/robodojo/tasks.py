"""RoboDojo's 54 runnable simulation tasks.

Each row is ``(name, dimension, step_lim, eval_nums, description)``, from RoboDojo
(https://github.com/RoboDojo-Benchmark/RoboDojo) at commit ``c3af1ac``:

* order and ``dimension``: the capability groups of
  ``scripts/internal/task_inventory.py`` (``DIMENSION_TASKS``, from
  https://robodojo-benchmark.com/doc/sim-tasks/), each base task followed by its
  ``_random`` variant where one exists;
* ``step_lim``: ``self.step_lim`` in ``task/RoboDojo/tasks/<task>.py``
  (``take_action`` calls);
* ``eval_nums``: ``task/RoboDojo/config/_task.yml`` (default 50);
* ``description``: the first ``gen_instruction`` template. The language-grounded
  tasks fill theirs per episode (colours, categories, the target object); their
  description here names the slots, and the episode's instruction comes from the env.
"""

from __future__ import annotations

TASKS: tuple[tuple[str, str, int, int, str], ...] = (
    ("stack_bowls", "generalization", 800, 25, "Stack the three bowls together."),
    ("stack_bowls_random", "generalization", 800, 25, "Stack the three bowls together."),
    ("push_T", "generalization", 600, 25,
     "Push the T-shaped block to align it precisely with the gray T-shaped pad."),
    ("push_T_random", "generalization", 600, 25,
     "Push the T-shaped block to align it precisely with the gray T-shaped pad."),
    ("pack_objects_into_box", "generalization", 1300, 25,
     "Place all the objects into the box with their front sides facing left."),
    ("pack_objects_into_box_random", "generalization", 1300, 25,
     "Place all the objects into the box with their front sides facing left."),
    ("fold_clothes", "generalization", 500, 25, "Fold the clothes neatly."),
    ("fold_clothes_random", "generalization", 500, 25, "Fold the clothes neatly."),
    ("hang_mugs", "generalization", 800, 25, "Hang all the mugs on the mug rack."),
    ("hang_mugs_random", "generalization", 800, 25, "Hang all the mugs on the mug rack."),
    ("sweep_blocks", "generalization", 1000, 25,
     ("Pick up the broom, hand it over to the right hand, then use the dustpan to sweep "
     "the blocks.")),
    ("sweep_blocks_random", "generalization", 1000, 25,
     ("Pick up the broom, hand it over to the right hand, then use the dustpan to sweep "
     "the objects.")),
    ("pour_liquid_into_cup", "generalization", 400, 25,
     "Pour the liquid from the bottle into the cup."),
    ("pour_liquid_into_cup_random", "generalization", 400, 25,
     "Pour the liquid from the bottle into the cup."),
    ("make_toast", "generalization", 1400, 25,
     "Pick up two slices of bread, place them into the toaster, and press the lever down."),
    ("make_toast_random", "generalization", 1400, 25,
     "Pick up two slices of bread, place them into the toaster, and press the lever down."),
    ("arrange_largest_number", "generalization", 1050, 25,
     ("Arrange the numbers from left to right to form the largest possible number, and "
     "place them on the pad.")),
    ("arrange_largest_number_random", "generalization", 1050, 25,
     ("Arrange the numbers from left to right to form the largest possible number, and "
     "place them on the pad.")),
    ("sort_nesting_dolls_by_size", "generalization", 1050, 25,
     "Arrange the five nesting dolls in a row from left to right, from smallest to largest."),
    ("sort_nesting_dolls_by_size_random", "generalization", 1050, 25,
     "Arrange the five nesting dolls in a row from left to right, from smallest to largest."),
    ("store_laptop_and_headphones", "generalization", 800, 25,
     ("Hang the headphones on the headphone stand, close the laptop, then place it into "
     "the vertical laptop stand.")),
    ("store_laptop_and_headphones_random", "generalization", 800, 25,
     ("Hang the headphones on the headphone stand, close the laptop, then place it into "
     "the vertical laptop stand.")),
    ("stack_blocks", "generalization", 550, 25, "Stack the three blocks with different textures."),
    ("stack_blocks_random", "generalization", 550, 25,
     "Stack the three blocks with different textures."),
    ("cover_blocks", "memory", 800, 50,
     ("Cover the blocks from left to right, remember their colors, then uncover them in "
     "the order: red, green, and blue.")),
    ("match_and_pick_from_conveyor", "memory", 700, 50,
     ("Remember the first object on the conveyor, then pick the matching object when it "
     "appears again.")),
    ("swap_blocks", "memory", 700, 50,
     "Swap the two blocks using the empty mat, pressing the button after each move."),
    ("swap_T", "memory", 400, 50,
     ("Pick up the two T-shaped blocks, swap their positions, and place them back with the "
     "correct orientations.")),
    ("press_by_number", "memory", 700, 50,
     ("The robot presses each red button as many times as its card shows, left first, "
     "tapping blue to confirm each count. After the second confirmation, it returns both "
     "arms to their starting positions.")),
    ("imitate_sorting_sequence", "memory", 1600, 50,
     ("Observe the object placement order, remember it, then place the corresponding "
     "objects into the basket in the same order.")),
    ("fasten_screws", "precision", 1900, 50, "Screw each nut onto the bolt of the same color."),
    ("plug_in_charger", "precision", 400, 50, "Plug the charger into the power strip."),
    ("insert_tubes", "precision", 500, 50, "Insert the three tubes into the rack one by one."),
    ("pour_balls_into_vase", "precision", 600, 50,
     "Pour all the balls from the cup into the vase."),
    ("play_Xylophone", "precision", 500, 50,
     "Pick up the mallet and strike all xylophone keys from left to right."),
    ("deposit_coin", "precision", 300, 50,
     "Pick up the coin from the holder and insert it precisely into the coin bank."),
    ("insert_key", "precision", 300, 50,
     ("Pick up the key, hand it over to the other hand, insert it into the keyhole, then "
     "turn it.")),
    ("build_tower", "precision", 1050, 50,
     "Build a tower using the wooden blocks and wooden boards."),
    ("fill_pen_holder", "long-horizon", 1100, 50,
     ("Hold the pen holder with one hand, place all pens into it with the other hand, then "
     "put it back down.")),
    ("classify_objects", "long-horizon", 1100, 50,
     "Sort the objects by category into the three baskets."),
    ("put_bottles_into_dustbin", "long-horizon", 700, 50,
     "Pick up the bottles and throw them into the dustbin, using handover when needed."),
    ("play_tic_tac_toe", "long-horizon", 1100, 50,
     "Play tic-tac-toe as the first player and fill the board with the opponent."),
    ("fill_egg_holder", "long-horizon", 700, 50,
     "Place the four eggs from the basket into the egg holder, then close the lid."),
    ("organize_table", "long-horizon", 1000, 50,
     ("Place the alarm clock on the drawer, put the figurine on the stand, place the mouse "
     "on the mouse pad, and push the keyboard into the frame.")),
    ("make_kong", "long-horizon", 600, 50,
     "Wait for the opponent to discard a tile, then declare a kong with the matching tiles."),
    ("play_stacking_toy", "long-horizon", 1200, 50,
     "Place all stacking toy pieces onto the correct pegs."),
    ("align_blocks", "open", 200, 50,
     ("Use the set square to push the three blocks into a straight, aligned row, then reset "
     "the robot arm.")),
    ("general_pickup", "open", 200, 50, "Pick up the <target> by 10 cm."),
    ("solve_equation", "open", 300, 50,
     ("Complete the equation by selecting the correct missing number or operator and "
     "placing it on the pad, then reset the robot arm.")),
    ("stack_blocks_by_language", "open", 400, 50,
     ("Stack the blocks from bottom to top in the order of <color>, <color>, and <color>, "
     "then reset the robot arm.")),
    ("classify_objects_by_language", "open", 1100, 50,
     ("Put <category> objects into the left basket, <category> objects into the middle "
     "basket, and <category> objects into the right basket, then reset the robot arm.")),
    ("pick_from_conveyor_by_image", "open", 700, 50,
     ("Lift the basket more than 8 cm, identify the target object on the conveyor according "
     "to the image on the board, pick it up, and place it into the basket.")),
    ("store_tools_in_toolbox", "open", 900, 50,
     "Place each tool into its matching position in the toolbox, then reset the robot arm."),
    ("pour_by_language", "open", 800, 50,
     ("Pour the liquid from each <color> bottle into its <color> bowl, first to third, "
     "then reset the robot arm.")),
)
