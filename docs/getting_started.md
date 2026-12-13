# Getting started

**English** | [简体中文](./getting_started.zh-CN.md)

What comes after the README's [Quick start](../README.md#quick-start): long
runs that resume and split across workers, and a policy for your own system.
The files this page uses are in [`examples/`](../examples/README.md); copy them
and run them from the repository root.

- [Long runs: resume and split](#long-runs-resume-and-split)
- [Write a policy](#write-a-policy)
- [Run a method in its own environment](#run-a-method-in-its-own-environment)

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

[`examples/split_and_merge.sh`](../examples/split_and_merge.sh) runs these three
commands, measures the wall time and writes the parts to `OUT_DIR` (a temporary
directory by default).

A single slice reports `partial (2/3 tasks complete)` instead of an average;
the merged summary has the suite's averages. The episode-log format and merge
rules are in the [API reference](api.md#episode-log-and-resume).

## Write a policy

[`examples/my_policy.py`](../examples/my_policy.py) is the smallest one: it
subclasses `Policy`, implements `act` and sets `name`.

```bash
hibench run reach --policy examples/my_policy.py:MyPolicy -p gain=0.5
```

1. **Subclass `Policy`** and implement `act(observation, episode) -> Action`,
   or pass `act=` to `Policy`. The default `rollout(robot, episode)` connects,
   resets, sends one action per observation until `robot.done` (or until a
   command raises `EpisodeOver`) and disconnects; it is unpaced, so a policy for
   a real robot paces itself. A system that does not act step by step (an agent,
   a real-robot stack) overrides `rollout` instead. Treat `robot` as any hiRobot
   robot; `episode` carries the instruction, the seed and the budgets.
2. **Keep driver calls on one thread** per task: the thread that calls `rollout`,
   or one thread the policy owns.
3. **Name it on the command line** by where the class lives:
   `--policy path/to/my_policy.py:MyPolicy` loads the file, and
   `--policy mypkg.bench:MyPolicy` imports the module. Set the class attribute
   `name` (else the class name is used): the run's identity records that name,
   not the path, so the same file in another checkout still resumes and merges.
   The path goes to `meta["policy_source"]`. A package can instead register a
   short name:
   ```toml
   [project.entry-points."hibench.policies"]
   mypolicy = "mypkg.bench:MyPolicy"
   ```
   Options from `hibench run -p key=value` arrive as keyword arguments. They are
   recorded as the run's identity, so take whatever identifies the model (a
   checkpoint path or hash) as an option. The exception is `endpoint` (and any
   other name in `Policy.location_options`): it says where the system runs, not
   which system it is, so it is recorded in `meta["policy_location"]` and left
   out of the identity.

See [Policy](api.md#policy) and [Evaluator](api.md#evaluator) in the
API reference for what the robot allows and refuses during an episode.

## Run a method in its own environment

A benchmark's environment and a method's environment often cannot be one
environment: LIBERO needs numpy 1.24 and robosuite 1.4, a model needs its own
torch and CUDA, an agent its own SDKs. Then the method runs as a server in its
own environment, and the benchmark's environment installs only the method's
light client. The policy that connects the two is a glue script that the method
repo keeps at `examples/benchmark/hibench_policy.py`, outside its core package,
and that you name by path. [`examples/hibench_policy.py`](../examples/hibench_policy.py) is a
template for one: it sends each observation to `-p endpoint=` and executes the
action that comes back, over a placeholder JSON protocol that each method
replaces with its own. The real ones are hiVLA's and hiAgent's:

```bash
# the method's environment
hivla serve --config <hiVLA checkout>/examples/openpi/pi05_libero.yaml --host 127.0.0.1 --port 8011
hiagent serve --port 8021

# the benchmark's environment (the one `hibench setup libero` builds)
hibench run libero --policy <hiVLA checkout>/examples/benchmark/hibench_policy.py:HiVlaPolicy \
    -p endpoint=http://127.0.0.1:8011 -p model=<id>
hibench run libero --policy <hiAgent checkout>/examples/benchmark/hibench_policy.py:HiAgentPolicy \
    -p endpoint=http://127.0.0.1:8021 -p agent=rpent -p backend=claude
```

> [!NOTE]
> The glue scripts import hiBench and the method's client, so the benchmark's
> environment installs `hivla[client]`, or `hiagent` with `hirobot[mcp]`. The
> methods' core packages do not import hiBench, and hiBench does not import them.
> The scripts set `name = "hivla"` / `"hiagent"`, so their runs have the same
> identity as runs made with the old registered names. The methods no longer
> register those names, so `--policy hivla` and `--policy hiagent` fail with an
> error that points to the script.

The protocol stays in this process: the seed, the reset, the step and wall-clock
budgets and the verdict are the `Evaluator`'s, and the method cannot reset the
scene or change the score. A VLA answers one request per observation; an agent
gets the episode started and calls back into robot tools that the policy opens
for that episode. Either way, the calls into the simulator still happen on the
rollout thread: LIBERO's EGL rendering returns a corrupted image, without an
error, when called from any other thread.

To split a suite across workers, give each worker its own `--tasks` and, for a
model that serves one episode at a time, its own server:

```bash
POLICY=<hiVLA checkout>/examples/benchmark/hibench_policy.py:HiVlaPolicy
hibench run libero --policy $POLICY -p endpoint=http://127.0.0.1:8011 -p model=<id> --tasks 0-4 --out w0.json
hibench run libero --policy $POLICY -p endpoint=http://127.0.0.1:8012 -p model=<id> --tasks 5-9 --out w1.json
hibench merge w0.json w1.json --out summary.json
```

Because `endpoint` is not part of the run's identity, the two parts merge, and a
run resumes against a server on a new port. What tells models apart is the
other options, so pass the model as one (`-p model=<id>`). `hiagent serve` listens on
127.0.0.1 by default; `hivla serve` uses the config's `server.host`, so pass
`--host 127.0.0.1` as above. A server on another host exposes robot control to
that network.
