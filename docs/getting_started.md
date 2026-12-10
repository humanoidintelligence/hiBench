# Getting started

**English** | [简体中文](./getting_started.zh-CN.md)

What comes after the README's [Quick start](../README.md#quick-start): long
runs that resume and split across workers, and a policy for your own system.

- [Long runs: resume and split](#long-runs-resume-and-split)
- [Write a policy](#write-a-policy)

## Long runs: resume and split

Each run appends one JSON line per episode as it ends, to `run.episodes.jsonl`
next to `--out run.json` (or to `--episodes PATH`). After a crash, rerun the
same command with `--resume`: it checks that the log comes from the same run and
skips the episodes already recorded. Rerunning without `--resume` stops rather
than overwrite the log.

`--tasks` takes ids and ranges (`0,3,5-9`), so several workers can each run a
slice of a suite. `hibench merge` combines their summaries and refuses parts
whose options, policy or protocol version differ:

```bash
hibench run reach --policy idle -o max_steps=10 --tasks 0-1 --out w0.json
hibench run reach --policy idle -o max_steps=10 --tasks 2 --out w1.json
hibench merge w0.json w1.json --wall-s 60 --out summary.json
```

A single slice reports `partial (2/3 tasks complete)` instead of an average;
the merged summary has the suite's averages. The episode-log format and merge
rules are in the [API reference](api.md#episode-log-and-resume).

## Write a policy

1. **Subclass `Policy`** and implement `act(observation, episode) -> Action`,
   or pass `act=` to `Policy`. The default `rollout(robot, episode)` connects,
   resets, sends one action per observation until `robot.done` (or until a
   command raises `EpisodeOver`) and disconnects; it is unpaced, so a policy for
   a real robot paces itself. A system that does not act step by step (an agent,
   a real-robot stack) overrides `rollout` instead. Treat `robot` as any hiRobot
   robot; `episode` carries the instruction, the seed and the budgets.
2. **Keep driver calls on one thread** per task: the thread that calls `rollout`,
   or one thread the policy owns.
3. **Register it** from your package:
   ```toml
   [project.entry-points."hibench.policies"]
   mypolicy = "mypkg.bench:MyPolicy"
   ```
   Options from `hibench run -p key=value` arrive as keyword arguments. They are
   recorded as the run's identity, so take whatever identifies the model (a
   checkpoint path or hash) as an option.

See [Policy](api.md#policy) and [Evaluator](api.md#evaluator) in the
API reference for what the robot allows and refuses during an episode.
