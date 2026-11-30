# Changelog

English | [简体中文](./CHANGELOG.zh-CN.md)

User-facing changes in each hiBench release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1.0, any
release may change the API or the result format incompatibly; such changes are
listed under "Removed" or "Changed" and marked **breaking**. A change that makes
old scores of a suite incomparable bumps that benchmark's `version`.

## [0.0.1] - 2026-11-30

First public release: an evaluation layer that runs robot benchmarks under their
published protocols and scores a policy through a plain hiRobot `Robot`.
Needs hiRobot 0.0.9 or later.

### Added

- **Contracts**: `Benchmark` (tasks, scene, seeds, budgets, `judge`, metrics,
  `version`), `Policy` (`act` or `rollout`, `robot()` for real-robot suites) and
  `Evaluator`, the `hirobot.Layer` handed to the policy that forces the seed,
  counts steps, latches success and refuses commands once the episode is over.
- **Runner and results**: `run_benchmark`, `SuiteResult` with micro and macro
  success rates, per-group summaries and 95% intervals (`hibench.stats`), a
  per-episode JSONL log with resume, and `merge` for workers that split a run.
- **CLI**: `hibench list`, `policies`, `tasks`, `run` and `merge`.
- **Benchmarks**: `reach` (dependency-free toy suite), `metaworld`, `libero`,
  `vla_arena`, `robotwin`, `domino`, `robodojo`, `adroit`, `handson`, `robocasa`,
  `simple`, `egobench`, `bigym`, `locomanilab`, `robocasa365`, `vln_ce` and `vla_eval`, each
  with its simulator as an extra and tests against a fake simulator. None has a model baseline yet.
- **Policies**: the built-in `idle`, for checking a suite without a model.

[0.0.1]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.1
