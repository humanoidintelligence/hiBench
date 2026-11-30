"""DOMINO tasks: name, step limit and description, in name order.

Generated from DOMINO commit
``9c94f2d3a700fff3b65f041df4038d497139ed1f``: the tasks of ``envs/*.py`` (DOMINO has no
eval task list), ``task_config/_eval_step_limit.yml`` (step limit) and
``description/task_instruction/<task>.json`` (``full_description``).

DOMINO is Apache-2.0-licensed.
"""

TASKS = (
    ('adjust_bottle', 400, 'Pick up the bottle on the table headup with the correct arm'),
    ('beat_block_hammer', 400, 'there is a hammer and a block on the table, use the arm to <grab the hammer> and <beat the block>'),
    ('click_alarmclock', 400, "click the alarm clock's center of the top side button on the table"),
    ('click_bell', 400, "click the <bell's top center> on the table"),
    ('dump_bin_bigbin', 600, 'Grab the small bin and pour the balls into the big bin'),
    ('grab_roller', 400, 'use both arms to grab the roller on the table'),
    ('handover_block', 800, 'use the left arm to grasp the red block on the table, handover it to the right arm and place it on the blue pad'),
    ('handover_mic', 600, 'Use one arm to grasp the microphone on the table and handover it to the other arm'),
    ('hanging_mug', 900, 'Use left arm to pick the mug on the table, rotate the mug and put the mug down in the middle of the table, use the right arm to pick the mug and hang it onto the rack.'),
    ('move_can_pot', 400, 'there is a can and a pot on the table, use one arm to <pick up the can> and <move it to beside the pot>'),
    ('move_pillbottle_pad', 400, 'Use one arm to pick the pillbottle and place it onto the pad.'),
    ('move_playingcard_away', 400, 'use the arm to <pick up the playing card> and <move it away from the table>.For example, if the playing card is on the outward side of the table, you should move it further outward side of the table.'),
    ('move_stapler_pad', 400, 'use appropriate arm to move the stapler to a colored mat'),
    ('place_a2b_left', 400, 'use appropriate arm to place object A on the left of object B'),
    ('place_a2b_right', 400, 'use appropriate arm to place object A on the right of object B'),
    ('place_bread_basket', 700, 'if there is one bread on the table, use one arm to grab the bread and put it in the basket, if there are two breads on the table, use two arms to simultaneously!!! grab up two breads and put them in the basket'),
    ('place_bread_skillet', 500, 'if there is one bread on the table, use one arm to grab the bread and put it into the skillet'),
    ('place_can_basket', 700, 'use one arm to pick up the can, put it into the basket, and use another arm to lift the basket'),
    ('place_container_plate', 400, 'place the container onto the plate'),
    ('place_empty_cup', 500, 'use an arm to place the empty cup on the coaster'),
    ('place_fan', 400, 'grab the fan and place it on a colored mat, <make sure the fan is facing the robot!(THIS MUST BE REFERRED TO>'),
    ('place_mouse_pad', 400, 'grab the mouse and place it on a colored mat'),
    ('place_object_basket', 700, 'use one arm to grab the target object and put it in the basket, then use the other arm to grab the basket, and finally move the basket slightly away'),
    ('place_object_scale', 400, 'use one arm to grab the object and put it on the scale'),
    ('place_object_stand', 400, 'use appropriate arm to place the object on the stand'),
    ('place_phone_stand', 400, 'pick up the phone and put it on the phone stand'),
    ('place_shoe', 500, 'use one arm to grab the shoe from the table and place it on the mat'),
    ('press_stapler', 400, 'Use one arm to press the stapler.'),
    ('put_bottles_dustbin', 1700, 'use arms to grab the bottle(s) and put them into the dustbin to the left of the table'),
    ('put_object_cabinet', 700, "use {a} to open the cabinet's drawer, and use another arm to put the object on the table to the drawer."),
    ('rotate_qrcode', 400, 'Use arm to catch the qrcode board on the table, pick it up and rotate to let the qrcode face towards you'),
    ('scan_object', 500, 'Use one arm to pick the scanner and use the other arm to pick the object, and use the scanner to scan the object'),
    ('shake_bottle', 700, 'Shake the bottle with proper arm'),
    ('shake_bottle_horizontally', 700, 'Shake the bottle horizontally with proper arm'),
    ('stamp_seal', 400, 'Grab the stamp and stamp onto the specific color mat'),
)
