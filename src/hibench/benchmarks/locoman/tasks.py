"""LocoMan's 36 released evaluation tasks (HF ``Zhutengjie/LocoMan``, code commit ``1ccfdde``).

Generated from ``data/eval_tasks_six_categories/task_profiles.json`` (prompt, source
task) and ``eval_timeouts.json`` (``sonic_1_1``: simulation seconds after the 0.4 s
warmup); do not edit by hand. One row per task: ``(name, source, category, timeout_s,
prompt)``, in the profile's order. ``source`` is ``<collection>/<task>``, the ID
upstream's checker keys on (``eval/sync_eval_mujoco/task_ids.py``).
"""

TASKS = [
    ('Upper-Body-Manipulation/task1', 'sonic_0/task16', 'Upper-Body-Manipulation', 20.0, 'Open the microwave door, then close it.'),
    ('Upper-Body-Manipulation/task2', 'sonic_0/task17', 'Upper-Body-Manipulation', 10.0, 'Close the laptop on the workbench.'),
    ('Upper-Body-Manipulation/task3', 'sonic_1_1/task12', 'Upper-Body-Manipulation', 13.0, 'Open the top drawer.'),
    ('Upper-Body-Manipulation/task4', 'sonic_1_1/task55', 'Upper-Body-Manipulation', 13.0, 'Pick up the object from the table, then put it in the box.'),
    ('Upper-Body-Manipulation/task5', 'sonic_1_1/task66', 'Upper-Body-Manipulation', 16.0, 'Press the door handle down, then push the door open.'),
    ('Upper-Body-Manipulation/task6', 'sonic_1_1/task67', 'Upper-Body-Manipulation', 13.0, 'Pick up the candle from the cabinet top, then put it in the trash bin.'),
    ('Lower-Body-Control/task1', 'sonic_0/task3', 'Lower-Body-Control', 10.0, 'Push the door open.'),
    ('Lower-Body-Control/task2', 'sonic_0/task5', 'Lower-Body-Control', 10.0, 'Kick the object forward along the floor.'),
    ('Lower-Body-Control/task3', 'sonic_1_1/task51', 'Lower-Body-Control', 10.0, 'Kick the ball into the goal.'),
    ('Lower-Body-Control/task4', 'sonic_1_1/task59', 'Lower-Body-Control', 17.0, 'Push the door open.'),
    ('Lower-Body-Control/task5', 'sonic_1_1/task76', 'Lower-Body-Control', 12.0, 'Step over the obstacle.'),
    ('Lower-Body-Control/task6', 'sonic_1_1/task77', 'Lower-Body-Control', 14.0, 'Step on the pedal to open the trash bin lid.'),
    ('Long-Horizon-Execution/task1', 'sonic_1_1/task13', 'Long-Horizon-Execution', 35.0, 'Open the toilet lid, then put the plunger in the toilet.'),
    ('Long-Horizon-Execution/task2', 'sonic_1_1/task38', 'Long-Horizon-Execution', 48.0, 'Take the bottle out of the top drawer, then put it in the box, then move the box onto the table.'),
    ('Long-Horizon-Execution/task3', 'sonic_1_1/task44', 'Long-Horizon-Execution', 40.0, 'Put the soap dispenser in the cabinet under the sink.'),
    ('Long-Horizon-Execution/task4', 'sonic_1_1/task70', 'Long-Horizon-Execution', 42.0, 'Put the bottle from the cabinet top into the fridge, then close the fridge door.'),
    ('Long-Horizon-Execution/task5', 'sonic_1_1/task71', 'Long-Horizon-Execution', 41.0, 'Put the candle in the bowl, then put the mug in the upper left drawer of the dresser, then close the drawer.'),
    ('Long-Horizon-Execution/task6', 'sonic_1_1/task75', 'Long-Horizon-Execution', 20.0, 'Open the top drawer, then put the can inside.'),
    ('Bimanual-Coordination/task1', 'sonic_0/task14', 'Bimanual-Coordination', 20.0, 'Pick up the box from the table, then put it on the hand truck.'),
    ('Bimanual-Coordination/task2', 'sonic_0/task51', 'Bimanual-Coordination', 18.0, 'Lift the stool, then carry it.'),
    ('Bimanual-Coordination/task3', 'sonic_1_1/task18', 'Bimanual-Coordination', 39.0, 'Move the box to the lower shelf.'),
    ('Bimanual-Coordination/task4', 'sonic_1_1/task30', 'Bimanual-Coordination', 16.0, 'Pick up the box from the floor.'),
    ('Bimanual-Coordination/task5', 'sonic_1_1/task40', 'Bimanual-Coordination', 21.0, 'Move the box from the cabinet top to the table.'),
    ('Bimanual-Coordination/task6', 'sonic_1_1/task60', 'Bimanual-Coordination', 17.0, 'Pick up the box from the floor, then put it on the table.'),
    ('Whole-Body-Coordination/task1', 'sonic_0/task19', 'Whole-Body-Coordination', 42.0, 'Push the chair toward the desk.'),
    ('Whole-Body-Coordination/task2', 'sonic_0/task22', 'Whole-Body-Coordination', 22.0, 'Pick up the hourglass from the workbench, then put it in the bottom drawer.'),
    ('Whole-Body-Coordination/task3', 'sonic_0/task37', 'Whole-Body-Coordination', 36.0, 'Pick up the bottle from the cabinet, then put it in the trash bin.'),
    ('Whole-Body-Coordination/task4', 'sonic_0/task45', 'Whole-Body-Coordination', 20.0, 'Pick up the bottle from the table, then put it in the trash bin.'),
    ('Whole-Body-Coordination/task5', 'sonic_real/task1', 'Whole-Body-Coordination', 15.0, 'Pick up the yogurt bottle from the floor and stand up while holding it.'),
    ('Whole-Body-Coordination/task6', 'sonic_1_1/task39', 'Whole-Body-Coordination', 16.0, 'Push the cart into the garage.'),
    ('Postural-Adaptation/task1', 'sonic_1_1/task14', 'Postural-Adaptation', 26.0, 'Move the mug from the tabletop to the shelf below.'),
    ('Postural-Adaptation/task2', 'sonic_1_1/task15', 'Postural-Adaptation', 20.0, 'Move the can to the lower shelf.'),
    ('Postural-Adaptation/task3', 'sonic_1_1/task16', 'Postural-Adaptation', 18.0, 'Move the can to the upper shelf.'),
    ('Postural-Adaptation/task4', 'sonic_1_1/task25', 'Postural-Adaptation', 13.0, 'Pick up the basket from the floor.'),
    ('Postural-Adaptation/task5', 'sonic_1_1/task31', 'Postural-Adaptation', 30.0, 'Move the brush from the top shelf of the cart to the bottom shelf.'),
    ('Postural-Adaptation/task6', 'sonic_1_1/task89', 'Postural-Adaptation', 18.0, 'Pick up the watering can from the floor, then put it on the table.'),
]
