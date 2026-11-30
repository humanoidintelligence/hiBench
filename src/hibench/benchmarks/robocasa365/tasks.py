"""The 50 RoboCasa365 ``target50`` tasks: name, split, registry horizon, instruction.

Built from RoboCasa365's ``TARGET_TASKS`` (``robocasa/utils/dataset_registry.py``)
and ``get_task_horizon`` (``robocasa/utils/dataset_registry_utils.py``) at commit
``e1e5355``. The three splits are the ones RoboCasa365's leaderboard scores:

* ``atomic_seen`` (18): single-stage tasks (one pick-place, open/close, turn-on,
  etc.), seen object instances;
* ``composite_seen`` (16): multi-stage tasks built from seen stages;
* ``composite_unseen`` (16): multi-stage tasks with unseen stage compositions.

``horizon`` is the task's ``get_task_horizon`` (control steps at 20 Hz), the step
budget RoboCasa365's own eval (``openpi`` fork ``examples/robocasa/main.py``) runs
each episode to. ``instruction`` is one episode's ``annotation.human.task_description``
(seed 0, ``pretrain`` split); the real env resamples objects per episode, so the
exact wording (which drawer, which object) varies, but the task is fixed.

The tuple is ``(name, split, horizon, instruction)``.
"""

from __future__ import annotations

#: Splits, in leaderboard order; their task counts are 18 / 16 / 16.
SPLITS = ("atomic_seen", "composite_seen", "composite_unseen")

#: ``(name, split, horizon, instruction)`` for the 50 target tasks, in split order.
TASKS: tuple[tuple[str, str, int, str], ...] = (
    # ---- atomic_seen (18) --------------------------------------------------
    ("CloseBlenderLid", "atomic_seen", 900,
     "Close the blender lid by securely placing the lid on top."),
    ("CloseFridge", "atomic_seen", 900, "Close the fridge door."),
    ("CloseToasterOvenDoor", "atomic_seen", 450, "Close the toaster oven door."),
    ("CoffeeSetupMug", "atomic_seen", 600,
     "Pick the mug from the counter and place it under the coffee machine dispenser."),
    ("NavigateKitchen", "atomic_seen", 450, "Navigate to the electric kettle."),
    ("OpenCabinet", "atomic_seen", 1050, "Open the cabinet door."),
    ("OpenDrawer", "atomic_seen", 750, "Open the drawer."),
    ("OpenStandMixerHead", "atomic_seen", 450, "Open the stand mixer head."),
    ("PickPlaceCounterToCabinet", "atomic_seen", 750,
     "Pick the object from the counter and place it in the cabinet."),
    ("PickPlaceCounterToStove", "atomic_seen", 600,
     "Pick the object from the plate and place it in the pan."),
    ("PickPlaceDrawerToCounter", "atomic_seen", 750,
     "Pick the object from the drawer and place it on the counter."),
    ("PickPlaceSinkToCounter", "atomic_seen", 900,
     "Pick the object from the sink and place it on the plate located on the counter."),
    ("PickPlaceToasterToCounter", "atomic_seen", 600, "Place the toasted item on a plate."),
    ("SlideDishwasherRack", "atomic_seen", 450, "Fully slide the top dishwasher rack in."),
    ("TurnOffStove", "atomic_seen", 750, "Turn off the burner of the stove."),
    ("TurnOnElectricKettle", "atomic_seen", 450,
     "Press down the lever to turn on the electric kettle."),
    ("TurnOnMicrowave", "atomic_seen", 450, "Press the start button on the microwave."),
    ("TurnOnSinkFaucet", "atomic_seen", 600, "Turn on the sink faucet."),
    # ---- composite_seen (16) ----------------------------------------------
    ("DeliverStraw", "composite_seen", 2550,
     ("Take a straw from the drawer in front and place it inside the glass cup on the dining "
      "counter.")),
    ("GetToastedBread", "composite_seen", 3000,
     ("Start the toaster. Once the lever pops up, take the bread to the plate on the dining "
      "counter.")),
    ("KettleBoiling", "composite_seen", 1500,
     "Pick the kettle from the counter and place it on a stove burner. Then turn the burner on."),
    ("LoadDishwasher", "composite_seen", 1800,
     ("Pick up the cup and bowl from the counter, place them in the dishwasher, and close the "
      "dishwasher door.")),
    ("PackIdenticalLunches", "composite_seen", 3900,
     ("Place one broccoli and one steak in each tupperware on the nearby counter, to pack two "
      "identical lunches.")),
    ("PreSoakPan", "composite_seen", 2400,
     "Pick the pan and sponge and place them into the sink. Then turn on the water."),
    ("PrepareCoffee", "composite_seen", 1800,
     ("Pick the mug from the cabinet, place it under the coffee machine dispenser, and press the "
      "start button.")),
    ("RinseSinkBasin", "composite_seen", 1350,
     "Turn on the sink and manuever the spout to wash all locations of the sink basin."),
    ("ScrubCuttingBoard", "composite_seen", 1200,
     ("Pick up the sponge from the counter and clean the cutting board by briefly scrubbing or "
      "pressing down on the cutting board. Once finished, release the sponge.")),
    ("SearingMeat", "composite_seen", 4350,
     ("Grab the pan from the cabinet and place it on the rear right burner on the stove. Then "
      "place the fish on the stove and turn the burner on.")),
    ("SetUpCuttingStation", "composite_seen", 2400,
     ("Pick up the knife from the drawer and place it on the cutting board. Then place the meat "
      "from the plate to the cutting board.")),
    ("StackBowlsCabinet", "composite_seen", 2100,
     ("Pick up the bowls on the counter and stack them on top of one another in the open cabinet. "
      "Place the smaller bowl on top of the larger bowl.")),
    ("SteamInMicrowave", "composite_seen", 2100,
     ("Pick the broccoli from the sink and place it in the bowl. Then pick the bowl and place it "
      "in the microwave. Then close the microwave door and press the start button.")),
    ("StirVegetables", "composite_seen", 2400,
     ("Put the sweet potato and onion in the pot. Retrieve the spatula and lightly stir the "
      "vegetables in the pot.")),
    ("StoreLeftoversInBowl", "composite_seen", 2550,
     ("Pick the chicken drumstick and eggplant from their plates and place them in the bowl. Then "
      "put the bowl in the fridge.")),
    ("WashLettuce", "composite_seen", 1650,
     "Wash the lettuce in the sink by running water over it."),
    # ---- composite_unseen (16) --------------------------------------------
    ("ArrangeBreadBasket", "composite_unseen", 4350,
     ("Open the cabinet, pick up the bread from the cabinet and place it in the basket. Then move "
      "the basket to the dining counter.")),
    ("ArrangeTea", "composite_unseen", 2250,
     ("Pick the kettle from the counter and place it on the tray. Then pick the mug from the "
      "cabinet and place it on the tray. Then close the cabinet doors.")),
    ("BreadSelection", "composite_unseen", 1950,
     ("From the different types of pastries on the counter, select a croissant and place it on the "
      "cutting board. Then retrieve a jar of jam from the cabinet and place it alongside the "
      "croissant on the cutting board.")),
    ("CategorizeCondiments", "composite_unseen", 1650,
     ("Put the shaker and condiment bottle from the counter next to their counterparts in the "
      "cabinet.")),
    ("CuttingToolSelection", "composite_unseen", 1200,
     "Place the appropriate cutting tool for cutting the carrot skin on the cutting board."),
    ("GarnishPancake", "composite_unseen", 2700,
     ("Take the strawberry from the fridge and place it on top of the pancake, located on the "
      "dining counter.")),
    ("GatherTableware", "composite_unseen", 2250,
     "Gather all objects into one cabinet and sort the glasses and bowls to opposite sides."),
    ("HeatKebabSandwich", "composite_unseen", 2700,
     ("Pick up the kebab skewer and baguette bread, and place them inside the toaster oven. Close "
      "the toaster oven door and start by setting the timer.")),
    ("MakeIceLemonade", "composite_unseen", 3000,
     ("Grab a lemon wedge from the fridge and one ice cube from the ice bowl, and put them in the "
      "glass of lemonade.")),
    ("PanTransfer", "composite_unseen", 1800,
     ("Pick up the pan and dump the vegetables in it onto the plate. Then return the pan to the "
      "stove.")),
    ("PortionHotDogs", "composite_unseen", 2250,
     "Place one bun and one sausage from the bowl on each plate."),
    ("RecycleBottlesByType", "composite_unseen", 2850,
     ("Move the plastic bottles in the middle to the plastics group, and the glass bottles in the "
      "middle to the glass group.")),
    ("SeparateFreezerRack", "composite_unseen", 2400,
     ("Take the meat container that has the steak and place it on the second highest rack of the "
      "freezer. Then take the vegetable container that has the potato and lime and place it on the "
      "highest rack of the freezer.")),
    ("WaffleReheat", "composite_unseen", 4050,
     ("Open the microwave, place the bowl with waffle inside the microwave, then close the "
      "microwave door and turn it on.")),
    ("WashFruitColander", "composite_unseen", 3150,
     ("Put the colander in the sink, put the tangerine and mango in the colander, and turn on the "
      "sink faucet and pour water over the colander.")),
    ("WeighIngredients", "composite_unseen", 3000,
     "Pick the yogurt and place it on the digital scale for weighing, and close the cabinet."),
)

#: Task name -> its index in :data:`TASKS` (stable task id).
TASK_INDEX = {name: i for i, (name, *_rest) in enumerate(TASKS)}
