# Examples

How to use hiBench, one file per use. Copy them; run them from the repository root.
They run on the dependency-free `reach` suite, so they need only `pip install hibench`.

| File | What it shows | Run |
|---|---|---|
| [`my_policy.py`](my_policy.py) | The smallest policy: subclass `Policy`, implement `act`, set `name` | `hibench run reach --policy examples/my_policy.py:MyPolicy` |
| [`hibench_policy.py`](hibench_policy.py) | Template for a method repo's `examples/benchmark/hibench_policy.py`: a policy that asks a model server at `-p endpoint=` (`urllib` only, placeholder JSON protocol) | `hibench run reach --policy examples/hibench_policy.py:RemotePolicy -p endpoint=http://127.0.0.1:8011 -p model=<id>` (needs your server) |
| [`split_and_merge.sh`](split_and_merge.sh) | Split a suite across workers with `--tasks`, then `hibench merge` | `examples/split_and_merge.sh` (`OUT_DIR=`, `POLICY=`, `HIBENCH=` to change) |

The [getting started guide](../docs/getting_started.md) explains each of them.
