# Contributing to hiBench

English | [简体中文](./CONTRIBUTING.zh-CN.md)

hiBench runs robot benchmarks under their published protocols and scores the
system under evaluation through a plain hiRobot `Robot`. Most contributions add
a benchmark suite, check a suite against a published number, or add a policy
in another package. This page says what each kind of change needs so it can be
reviewed quickly.

## Set up

hiBench depends on [hiRobot](https://github.com/humanoidintelligence/hiRobot)
0.0.16 or later. Install it first (an editable checkout works), then:

```bash
git clone https://github.com/humanoidintelligence/hiBench.git && cd hiBench
pip install -e '.[dev]'          # a suite's extra ('.[libero]', ...) only in its own environment
python -m pytest                 # run from the repo root; no simulator, GPU or network needed
ruff check src tests examples    # line length 100, target py39
```

Every suite is tested against a fake simulator, so the full suite runs on any
machine. Simulator SDKs are imported only inside `make_robot` or the driver's
`connect`, so `import hibench` and most tests work without them. A test that
needs a simulator skips without it (`pytest.mark.skipif`).

## What a change needs

| Change | Add | Don't touch |
|---|---|---|
| New benchmark suite | A package `src/hibench/benchmarks/<name>/` with the driver and the `Benchmark`, registered through the `hibench.benchmarks` entry point; an extra with pinned versions; tests against a fake environment; a page `docs/benchmarks/<name>.md` and its `<name>.zh-CN.md`; a row in the suite table of `docs/benchmarks/README.md` | `Evaluator`, `runner.py`, other suites |
| Protocol change to a suite | The change, a bump of the benchmark's `version`, and the new source named in its docstring and page | Other suites |
| Port checked against a published number | The run (checkpoint, task set, trials, result with its interval) in the suite page's "Status" | Code, unless the check found a protocol difference |
| New policy | A file in its own repo, named by path (`--policy file.py:Class`; [template](examples/hibench_policy.py)), or a package that registers a name through the `hibench.policies` entry point | hiBench core: it never imports a model client |
| Core (`types.py`, `benchmark.py`, `evaluator.py`, `policy.py`, `runner.py`, result and log formats) | Open an issue first. Every suite and every saved result depends on these | |

[Add a benchmark](docs/benchmarks/README.md#add-a-benchmark) in the Benchmarks
page has the steps. In short:

- Follow the evaluation code the suite's published numbers come from (seeds,
  trials, budgets, control rate), and name it in the benchmark's docstring.
- What the reference eval client does to the environment (env seed, settle
  steps, image flips, action layout) belongs in the driver. What the model needs
  (normalization, resizing, action chunking) belongs in the policy.
- Scores come from the `Evaluator` and `Benchmark.judge`, never from what a
  policy reports about itself.
- If a suite needs something the `Robot` contract lacks, fix it in hiRobot
  rather than adding a benchmark API on the policy's path.
- Don't put local paths, hostnames or keys into shipped files. Read data roots
  from options or environment variables.

## Tests

- `tests/` encodes the contracts: the evaluator's rules, results and merging,
  the episode log and resume, and each suite against its fake environment. A
  change to one of them comes with a test for the new behavior.
- The tests cannot run a simulator. Say in the pull request what you ran
  (simulator version, tasks, trials, policy, the result), and add it to the
  suite page's "Status".

## Pull requests

- One topic per pull request. Keep refactors separate from behavior changes.
- The tests pass and `ruff check src tests examples` is clean.
- Update the docs your change makes wrong, in English and in the `.zh-CN.md`
  twin of each page: the suite table, `docs/api.md`,
  and the suite pages.
- Commit messages: a short summary line, then what changed and why.

## Reporting problems

Open a GitHub issue with the benchmark and its options, the policy, the hiBench
and hiRobot commits, the simulator's version, and the full error. For a wrong
score, include the summary JSON or the episode log.

## License

hiBench is licensed under [Apache-2.0](LICENSE). By contributing you agree that
your contribution is licensed under the same terms.
