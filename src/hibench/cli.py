"""``hibench`` command line: list benchmarks and policies, show tasks, run an evaluation, merge results."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from hibench.episodes import EpisodeLog, check_resumable, read_episodes
from hibench.registry import (
    available_benchmarks,
    available_policies,
    make_benchmark,
    make_policy,
)
from hibench.runner import parse_task_ids, run_benchmark, run_meta
from hibench.types import SuiteResult


def _parse_options(pairs: list[str]) -> dict[str, Any]:
    """``["suite=libero_10", "trials=5"]`` -> ``{"suite": "libero_10", "trials": 5}``."""
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--option expects key=value, got {pair!r}")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def _cmd_list(args: argparse.Namespace) -> int:
    for name in available_benchmarks():
        print(name)
    return 0


def _cmd_tasks(args: argparse.Namespace) -> int:
    bench = make_benchmark(args.benchmark, **_parse_options(args.option))
    for t in bench.tasks():
        print(f"{t.task_id:4d}  {t.name:32s} trials={t.trials:<3d} max_steps={t.max_steps:<5d} "
              f"{t.instruction}")
    return 0


def _cmd_policies(args: argparse.Namespace) -> int:
    for name in available_policies():
        print(name)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    bench = make_benchmark(args.benchmark, **_parse_options(args.option))
    policy = make_policy(args.policy, **_parse_options(args.policy_option))

    def report(task, rec) -> None:
        line = (f"task {rec.task_id} trial {rec.trial} seed={rec.seed} success={rec.success} "
                f"ended={rec.ended} steps={rec.steps} wall={rec.wall_s:.1f}s")
        print(line + (f" error={rec.error}" if rec.error else ""), flush=True)

    task_ids = parse_task_ids(args.tasks)
    episodes_path = args.episodes
    if episodes_path is None and args.out:
        stem = args.out.removesuffix(".json")
        episodes_path = stem + ".episodes.jsonl"
    if args.resume and not episodes_path:
        raise SystemExit("--resume needs --episodes or --out")
    meta = run_meta(bench, policy, task_ids=task_ids, trials=args.trials,
                    max_steps=args.max_steps)
    done = []
    if episodes_path and os.path.exists(episodes_path) and os.path.getsize(episodes_path):
        if not args.resume:
            raise SystemExit(f"{episodes_path} exists; pass --resume to continue it "
                             "or remove it to start over")
        header, done = read_episodes(episodes_path)
        try:
            check_resumable(header, meta, episodes_path)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        print(f"resuming {episodes_path}: {len(done)} episodes already done", flush=True)

    def on_episode(task, rec) -> None:
        report(task, rec)
        if log is not None:
            log(task, rec)

    log = EpisodeLog(episodes_path, meta) if episodes_path else None
    try:
        result = run_benchmark(bench, policy, task_ids=task_ids, trials=args.trials,
                               max_steps=args.max_steps,
                               continue_on_error=args.continue_on_error,
                               on_episode=on_episode, done=done)
    finally:
        if log is not None:
            log.close()
    _print_summary(result)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    parts = []
    for path in args.summaries:
        with open(path) as f:
            parts.append(SuiteResult.from_dict(json.load(f)))
    merged = SuiteResult.merge(parts)
    if args.wall_s:
        merged.meta["wall_s"] = args.wall_s
        merged.meta["episodes_per_hour"] = round(merged.num_episodes * 3600 / args.wall_s, 1)
    _print_summary(merged)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(merged.to_dict(), f, indent=2)
    return 0


def _print_summary(result: SuiteResult) -> None:
    for t in result.tasks:
        low, high = t.success_ci95
        print(f"  task {t.task_id:3d} {t.success_rate:6.1%} ({t.successes}/{t.episodes}, "
              f"95% CI {low:.1%}-{high:.1%})  {t.instruction}")
    for key, members in result.groups().items():
        for value, g in members.items():
            print(f"  {key}={value}: {_averages(g)}")
    line = _averages(result.summary())
    if not result.complete:
        line += (f"; over the {result.num_episodes} episodes that ran: "
                 f"{result.success_rate:.1%} ({result.successes}/{result.num_episodes})")
    print(f"{result.benchmark}: {line}")


def _averages(g: dict) -> str:
    """Micro and macro rates with 95% intervals, or why a group has no average."""
    if not g["complete"]:
        return (f"partial ({g['tasks_complete']}/{g['tasks_expected']} tasks complete), "
                "no micro / macro average")
    (ml, mh), (al, ah) = g["micro_ci95"], g["macro_ci95"]
    return (f"micro {g['micro_success_rate']:.1%} [{ml:.1%}, {mh:.1%}] / "
            f"macro {g['macro_success_rate']:.1%} [{al:.1%}, {ah:.1%}] "
            f"(95% CI; {g['tasks']} tasks, {g['episodes']} episodes)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hibench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list registered benchmarks").set_defaults(func=_cmd_list)

    p = sub.add_parser("tasks", help="list a benchmark's tasks")
    p.add_argument("benchmark")
    p.add_argument("--option", "-o", action="append", default=[], metavar="KEY=VALUE")
    p.set_defaults(func=_cmd_tasks)

    sub.add_parser("policies", help="list registered policies").set_defaults(func=_cmd_policies)

    p = sub.add_parser("run", help="evaluate a policy on a benchmark")
    p.add_argument("benchmark")
    p.add_argument("--policy", required=True,
                   help="registered policy: idle (built in) or a plug-in")
    p.add_argument("--option", "-o", action="append", default=[], metavar="KEY=VALUE",
                   help="benchmark option (repeatable); values are parsed as JSON when they can be")
    p.add_argument("--policy-option", "-p", action="append", default=[], metavar="KEY=VALUE",
                   help="policy option (repeatable), e.g. -p checkpoint=PATH")
    p.add_argument("--tasks", default="", help="task ids, e.g. 0-9 or 0,2,4 (default: all)")
    p.add_argument("--trials", type=int, default=None, help="episodes per task (default: protocol)")
    p.add_argument("--max-steps", type=int, default=None, help="default: per-task budget")
    p.add_argument("--continue-on-error", action="store_true",
                   help="score an episode whose policy raised as a failure and go on")
    p.add_argument("--out", default=None, help="write the summary JSON here")
    p.add_argument("--episodes", default=None, metavar="PATH.jsonl",
                   help="append one JSON line per episode as it ends "
                        "(default with --out X.json: X.episodes.jsonl)")
    p.add_argument("--resume", action="store_true",
                   help="continue the --episodes log of the same run, skipping recorded episodes")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("merge", help="merge summaries of workers that split a suite")
    p.add_argument("summaries", nargs="+")
    p.add_argument("--wall-s", type=float, default=None, help="wall time of the whole run")
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_merge)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
