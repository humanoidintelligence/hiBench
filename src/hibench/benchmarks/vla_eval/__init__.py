"""Bridge to vla-evaluation-harness: its ``StepBenchmark`` simulators as hiRobot drivers.

Covers the arm suites hiBench has no native driver for (SimplerEnv, LIBERO-plus,
-Pro, -Mem), plus vla-eval's own LIBERO to compare episode by episode with the
native ``libero`` benchmark. Registered as ``vla_eval`` through the
``hibench.benchmarks`` entry point; vla-eval and the simulators are imported
only when a robot connects (or a dynamic task list is asked for).
"""

from hibench.benchmarks.vla_eval.benchmark import VlaEvalBenchmark
from hibench.benchmarks.vla_eval.driver import VlaEvalRobot
from hibench.benchmarks.vla_eval.profiles import PROFILES, Profile

__all__ = ["PROFILES", "Profile", "VlaEvalBenchmark", "VlaEvalRobot"]
