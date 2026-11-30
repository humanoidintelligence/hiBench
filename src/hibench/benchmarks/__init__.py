"""Built-in benchmarks.

- ``reach`` (:mod:`.reach`): a dependency-free toy suite for tests, registered on import.
- ``libero`` (:mod:`.libero`): the LIBERO suites, registered through the
  ``hibench.benchmarks`` entry point and loaded on first lookup.
- ``robotwin`` (:mod:`.robotwin`): RoboTwin 2.0, registered the same way.
- ``domino`` (:mod:`.robotwin.domino`): DOMINO's dynamic tasks on the RoboTwin
  driver, registered the same way.

Simulator-backed suites keep their simulator imports lazy (inside the driver's
``connect``), so importing this package needs none of them.
"""

from hibench.benchmarks.reach import ReachBenchmark, ReachRobot

__all__ = ["ReachBenchmark", "ReachRobot"]
