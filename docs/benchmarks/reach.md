# reach

English | [简体中文](./reach.zh-CN.md)

Benchmark: `reach`. A dependency-free toy suite for checking the contracts,
runners and policies. Scores on it mean nothing.

| | |
|---|---|
| Embodiment | A 3-joint arm (`reach-arm`), 10 Hz, `POSITION` targets; each step moves each joint at most 0.2 rad toward its target |
| Tasks | `reach_zero`, `reach_up`, `reach_left`: bring the joints to a fixed goal vector, given in `Observation.extra["goal"]` and in the instruction |
| Protocol | 5 trials per task, 30 steps; the seed is the trial index and draws the start pose; success when every joint is within 0.05 rad of the goal, which ends the episode |
| Options | `trials` (5), `max_steps` (30), `tolerance` (0.05) |
| Environment | Nothing beyond the core |

```bash
hibench run reach --policy idle            # 0%: idle holds the start pose
```

The [quick example](../api.md#quick-example) in the API reference solves every task.
