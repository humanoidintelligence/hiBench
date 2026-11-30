"""RoboTwin 2.0 tasks: name, step limit and description, in RoboTwin's eval order.

Generated from RoboTwin commit
``ea8b21121ebb3cd201ff5b3fe361944ac94eda3f``: ``env_cfg/eval/all_tasks.yml`` (order),
``env_cfg/task_config/_eval_step_limit.yml`` (step limit, the ``step_lim`` the eval
stops at) and ``description/task_instruction/<task>.json`` (``full_description``).
Kept here so ``hibench tasks robotwin`` works without RoboTwin installed.

RoboTwin is MIT-licensed, Copyright (c) 2025 Tianxing Chen.
"""

TASKS = (
    ('adjust_bottle', 400, 'Pick up the bottle on the table head-up with the correct arm'),
    ('beat_block_hammer', 400, 'there is a hammer and a block on the table, use the arm to <grab the hammer> and <beat the block>'),
    ('blocks_ranking_rgb', 1200, '<Place> the red block, green block, and blue block <in the order> of red, green, and blue from left to right, <placing in a row>.'),
    ('blocks_ranking_size', 1200, 'there are three blocks on the table, the color of the blocks is random, move the blocks to the center of the table, and arrange them from largest to smallest, from left to right'),
    ('click_alarmclock', 400, "click the alarm clock's center of the top side button on the table"),
    ('click_bell', 400, "click the <bell's top center> on the table"),
    ('dump_bin_bigbin', 600, 'Grab the small bin and pour the balls into the big bin'),
    ('grab_roller', 400, 'use both arms to grab the roller on the table'),
    ('handover_block', 800, 'use the left arm to grasp the red block on the table, handover it to the right arm and place it on the blue pad'),
    ('handover_mic', 600, 'Use one arm to grasp the microphone on the table and handover it to the other arm'),
    ('hanging_mug', 900, 'Use left arm to pick the mug on the table, rotate the mug and put the mug down in the middle of the table, use the right arm to pick the mug and hang it onto the rack.'),
    ('lift_pot', 400, 'use BOTH!!! arms to lift the pot'),
    ('move_can_pot', 400, 'there is a can and a pot on the table, use one arm to <pick up the can> and <move it to beside the pot>'),
    ('move_pillbottle_pad', 400, 'Use one arm to pick the pillbottle and place it onto the pad.'),
    ('move_playingcard_away', 400, 'use the arm to <pick up the playing card> and <move it away from the table>.For example, if the playing card is on the outward side of the table, you should move it further outward side of the table.'),
    ('move_stapler_pad', 400, 'use appropriate arm to move the stapler to a colored mat'),
    ('open_laptop', 700, 'use one arm to open the laptop'),
    ('open_microwave', 1500, 'Use one arm to open the microwave.'),
    ('pick_diverse_bottles', 400, 'simultaneously pick up the two different bottles, one with each arm'),
    ('pick_dual_bottles', 400, 'simultaneously pick up one bottle with each arm'),
    ('place_a2b_left', 400, 'use appropriate arm to place object A on the left of object B'),
    ('place_a2b_right', 400, 'use appropriate arm to place object A on the right of object B'),
    ('place_bread_basket', 700, 'place every bread on the table into the basket, using the available arm or arms'),
    ('place_bread_skillet', 500, 'use one arm to lift and hold the skillet while the other arm places the bread into it'),
    ('place_burger_fries', 500, 'simultaneously pick up the hamburger and fries with both arms, then place both foods on the tray'),
    ('place_can_basket', 700, 'use one arm to pick up the can, put it into the basket, and use another arm to lift the basket'),
    ('place_cans_plasticbox', 800, 'simultaneously pick up both cans with separate arms, then place the left can and right can into the plastic box'),
    ('place_container_plate', 400, 'place the container onto the plate'),
    ('place_dual_shoes', 600, 'use both arms to pick up the two shoes on the table and put them in the shoebox, with the shoe tip pointing to the left'),
    ('place_empty_cup', 500, 'use an arm to place the empty cup on the coaster'),
    ('place_fan', 400, 'grab the fan and place it on a colored mat, <make sure the fan is facing the robot!(THIS MUST BE REFERRED TO>'),
    ('place_mouse_pad', 400, 'grab the mouse and place it on a colored mat'),
    ('place_object_basket', 700, 'use one arm to grab the target object and put it in the basket, then use the other arm to grab the basket, and finally move the basket slightly away'),
    ('place_object_scale', 400, 'use one arm to grab the object and put it on the scale'),
    ('place_object_stand', 400, 'use appropriate arm to place the object on the stand'),
    ('place_phone_stand', 400, 'pick up the phone and put it on the phone stand'),
    ('place_shoe', 500, 'use one arm to grab the shoe from the table and place it on the mat'),
    ('press_stapler', 400, 'Use one arm to press the stapler.'),
    ('put_bottles_dustbin', 1700, 'use arms to grab the bottles and put them into the dustbin to the left of the table'),
    ('put_object_cabinet', 700, 'use one arm to hold the object and the other arm to open the cabinet drawer, then place the object inside'),
    ('rotate_qrcode', 400, 'Use arm to catch the qrcode board on the table, pick it up, rotate to let the qrcode face towards you, then put it back on the table and release it'),
    ('scan_object', 500, 'simultaneously pick up the scanner and the object with separate arms, then scan the object'),
    ('shake_bottle', 700, 'Shake the bottle with proper arm'),
    ('shake_bottle_horizontally', 700, 'Shake the bottle horizontally with proper arm'),
    ('stack_blocks_three', 1200, 'build a three-block stack at the center by placing the red block first, the green block on red, and the blue block on green'),
    ('stack_blocks_two', 800, 'there are two blocks on the table, the color of the blocks is <red, green>, <move the blocks to the center of the table>, and <stack the geen block on the red block>'),
    ('stack_bowls_three', 1200, 'stack the three bowls on top of each other'),
    ('stack_bowls_two', 900, 'stack the two bowls on top of each other'),
    ('stamp_seal', 400, 'Grab the stamp and stamp onto the specific color mat'),
    ('turn_switch', 400, 'use the robotic arm to click the switch'),
)
