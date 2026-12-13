"""LIBERO-Mem task names, instructions, step budgets and subgoal counts, in LIBERO-Mem's order.

From LIBERO-Mem at commit ``0eee0defa4024e51511b6e15a79f30e9620209de`` (the commit the
``libero_mem`` extra pins):

* names and order: ``libero/libero/benchmark/libero_suite_task_map.py`` (``libero_mem``);
* instructions: the ``(:language ...)`` of each BDDL file, which is also what
  ``grab_language_from_filename`` derives from the name;
* budgets: ``TASK_LENGTHS`` in ``scripts/mem_6_run_evaluation_env_pred.py``;
* subgoals: the length of the goal's ``Sequence`` (the first branch of an ``Or``),
  what ``get_goal_sequence_len`` returns and the eval divides by for tiered success;
* memory dimension: the paper's grouping (arXiv 2511.11478, Table A.3): object
  motion (OM), object sequence (OS), object relations (OR), object occlusion (OO).

Kept here so ``hibench tasks libero_mem`` works without LIBERO-Mem installed. The
driver reads the instruction and the subgoal count from LIBERO-Mem itself when it
builds the scene.

LIBERO-Mem is MIT-licensed.
"""

#: ``(name, instruction, step budget, subgoals, memory dimension)``, task id = index.
TASKS = (
    ("KITCHEN_SCENE1_1_pick_up_the_bowl_and_place_it_back_on_the_plate",
     "pick up the bowl and place it back on the plate", 200, 1, "OM"),
    ("KITCHEN_SCENE1_2_lift_the_bottle_and_put_it_down_on_the_plate",
     "lift the bottle and put it down on the plate", 290, 1, "OM"),
    ("KITCHEN_SCENE1_3_lift_the_bowl_and_place_it_back_on_the_plate_3_times",
     "lift the bowl and place it back on the plate 3 times", 320, 3, "OS"),
    ("KITCHEN_SCENE1_4_pick_up_the_bottle_and_put_it_down_the_plate_3_times",
     "pick up the bottle and put it down the plate 3 times", 370, 3, "OS"),
    ("KITCHEN_SCENE1_5_lift_the_bowl_and_place_it_back_on_the_plate_5_times",
     "lift the bowl and place it back on the plate 5 times", 450, 5, "OS"),
    ("KITCHEN_SCENE1_6_pick_up_the_bowl_and_place_it_on_the_plate_7_times",
     "pick up the bowl and place it on the plate 7 times", 655, 7, "OS"),
    ("KITCHEN_SCENE1_7_swap_the_2_bowls_on_their_plates_using_the_empty_plate",
     "swap the 2 bowls on their plates using the empty plate", 480, 3, "OR"),
    ("KITCHEN_SCENE1_8_rotate_the_3_bowls_on_their_plates_from_left_to_right_using_the_empty_plate",
     "rotate the 3 bowls on their plates from left to right using the empty plate", 675, 4, "OR"),
    ("KITCHEN_SCENE1_9_put_the_cream_cheese_in_the_nearest_basket_and_place_that_basket_in_the_center",
     "put the cream cheese in the nearest basket and place that basket in the center", 390, 2,
     "OO"),
    ("KITCHEN_SCENE1_10_put_the_cream_cheese_in_the_nearest_basket_and_place_the_empty_basket_in_the_center",
     "put the cream cheese in the nearest basket and place the empty basket in the center", 390,
     2, "OO"),
)
