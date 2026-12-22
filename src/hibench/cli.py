"""``hibench`` command line: list benchmarks and policies, show or describe tasks, run an
evaluation, merge results, and install a suite's environment (``install`` / ``fetch`` /
``status``)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from typing import Any

from hibench.episodes import EpisodeLog, check_resumable, read_episodes
from hibench.registry import (
    available_benchmarks,
    available_policies,
    get_policy,
    make_benchmark,
    make_policy,
)
from hibench.runner import AGENT_STEP_FACTOR, TRACKS, parse_task_ids, run_benchmark, run_meta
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


def _cmd_describe(args: argparse.Namespace) -> int:
    from hibench import describe as ds

    if bool(args.benchmark) == args.all:
        raise SystemExit("hibench describe: name one benchmark or give --all")
    if args.all and args.option:
        raise SystemExit("hibench describe: --option needs one benchmark, not --all")
    ready = not args.no_check
    if args.all:
        entries = ds.describe_all(ready=ready, track=args.track)
    else:
        try:
            entries = [ds.describe(args.benchmark, _parse_options(args.option), ready=ready,
                                   track=args.track)]
        except (KeyError, ValueError) as exc:
            raise SystemExit(f"hibench describe: {exc.args[0] if exc.args else exc}") from None
    if args.json:
        print(ds.to_json(entries))
    else:
        for e in entries:
            print(ds.format_entry(e))
    return 0


def _cmd_policies(args: argparse.Namespace) -> int:
    for name in available_policies():
        print(name)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    bench = make_benchmark(args.benchmark, **_parse_options(args.option))
    try:
        get_policy(args.policy)
    except KeyError as e:  # unknown name: print the hint, not a traceback
        raise SystemExit(e.args[0]) from None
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
    if args.first_trial < 0:
        raise SystemExit(f"--first-trial must be 0 or more, got {args.first_trial}")
    if args.monitor_max_side is not None:
        if not args.monitor:
            raise SystemExit("--monitor-max-side needs --monitor")
        if args.monitor_max_side < 1:
            raise SystemExit(f"--monitor-max-side must be 1 or more, got {args.monitor_max_side}")
    meta = run_meta(bench, policy, task_ids=task_ids, trials=args.trials,
                    max_steps=args.max_steps, first_trial=args.first_trial, track=args.track)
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

    mon = None
    if args.monitor:
        from hibench.monitor import RunMonitor

        opts = {} if args.monitor_max_side is None else {"max_side": args.monitor_max_side}
        mon = RunMonitor(args.monitor, **opts)

    def on_episode(task, rec) -> None:
        if log is not None:  # first, so a printed episode is always in the log
            log(task, rec)
        report(task, rec)
        if mon is not None:
            mon.on_episode(task, rec)

    log = None
    try:
        with _sigterm_as_interrupt():
            log = EpisodeLog(episodes_path, meta) if episodes_path else None
            if mon is not None:
                mon.run_start(meta)
            try:
                result = run_benchmark(
                    bench, policy, task_ids=task_ids, trials=args.trials,
                    max_steps=args.max_steps, continue_on_error=args.continue_on_error,
                    on_episode=on_episode, done=done,
                    on_evaluator=mon.on_evaluator if mon else None,
                    on_episode_start=mon.on_episode_start if mon else None,
                    first_trial=args.first_trial, track=args.track)
            except KeyboardInterrupt:
                if mon is not None:
                    mon.run_end(None, interrupted=True)
                raise
            if mon is not None:
                mon.run_end(result.summary(), interrupted=False)
    finally:
        if log is not None:
            log.close()
        if mon is not None:
            mon.close()
    _print_summary(result)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
    return 0


class _sigterm_as_interrupt:
    """Within the block, SIGTERM raises :class:`KeyboardInterrupt` like Ctrl-C does.

    So a run stopped by a launcher (``kill``, a viewer's stop button) closes its
    evaluator, the policy and the episode log the same way. Main thread only; the
    previous handler is restored on exit.
    """

    def __enter__(self):
        self._old = None
        if threading.current_thread() is threading.main_thread():
            self._old = signal.signal(signal.SIGTERM, self._raise)
        return self

    def __exit__(self, *exc):
        if self._old is not None:
            signal.signal(signal.SIGTERM, self._old)
        return False

    @staticmethod
    def _raise(signum, frame):
        raise KeyboardInterrupt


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
    if result.action_modes:
        print(f"  action modes: {', '.join(result.action_modes)}")
    line = _averages(result.summary())
    if not result.complete:
        line += (f"; over the {result.num_episodes} episodes that ran: "
                 f"{result.success_rate:.1%} ({result.successes}/{result.num_episodes})")
    label = result.benchmark
    if result.track != "standard":
        label += (f" [{result.track} track, {result.meta['spec'].get('step_factor')}x step "
                  "budget; not comparable to standard runs]")
    print(f"{label}: {line}")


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

    p = sub.add_parser("describe", help="describe a benchmark: robot, simulator, tasks, "
                                        "variants, readiness here (--json for programs)")
    p.add_argument("benchmark", nargs="?", default="")
    p.add_argument("--all", action="store_true", help="every registered benchmark")
    p.add_argument("--option", "-o", action="append", default=[], metavar="KEY=VALUE",
                   help="benchmark option, e.g. -o suite=libero_10 for that variant's tasks")
    p.add_argument("--json", action="store_true", help="print JSON (schema 1)")
    p.add_argument("--no-check", action="store_true",
                   help="skip the environment check (ready is null)")
    p.add_argument("--track", choices=sorted(TRACKS), default="standard",
                   help="give that track's step budgets in tasks[].max_steps and its run "
                        "arguments in one_episode (default standard)")
    p.set_defaults(func=_cmd_describe)

    sub.add_parser("policies", help="list registered policies").set_defaults(func=_cmd_policies)

    p = sub.add_parser("run", help="evaluate a policy on a benchmark")
    p.add_argument("benchmark")
    p.add_argument("--policy", required=True,
                   help="a registered name (idle, or an entry-point plug-in), "
                        "path/to/file.py:ClassName or pkg.module:ClassName")
    p.add_argument("--option", "-o", action="append", default=[], metavar="KEY=VALUE",
                   help="benchmark option (repeatable); values are parsed as JSON when they can be")
    p.add_argument("--policy-option", "-p", action="append", default=[], metavar="KEY=VALUE",
                   help="policy option (repeatable), e.g. -p checkpoint=PATH")
    p.add_argument("--tasks", default="", help="task ids, e.g. 0-9 or 0,2,4 (default: all)")
    p.add_argument("--trials", type=int, default=None, help="episodes per task (default: protocol)")
    p.add_argument("--first-trial", type=int, default=0, metavar="K",
                   help="start each task at trial K (its protocol seed); with --trials 1, "
                        "trial K alone (default 0)")
    p.add_argument("--track", choices=sorted(TRACKS), default="standard",
                   help="evaluation track: 'agent' gives each episode "
                        f"{AGENT_STEP_FACTOR}x the suite's step budget for agents that act "
                        "through skills, recorded in the run spec (default standard)")
    p.add_argument("--max-steps", type=int, default=None,
                   help="default: per-task budget (times the track's factor)")
    p.add_argument("--continue-on-error", action="store_true",
                   help="score an episode whose policy raised as a failure and go on")
    p.add_argument("--out", default=None, help="write the summary JSON here")
    p.add_argument("--episodes", default=None, metavar="PATH.jsonl",
                   help="append one JSON line per episode as it ends "
                        "(default with --out X.json: X.episodes.jsonl)")
    p.add_argument("--resume", action="store_true",
                   help="continue the --episodes log of the same run, skipping recorded episodes")
    p.add_argument("--monitor", default=None, metavar="PATH.sock",
                   help="stream live state, camera frames and episode events to this local "
                        "socket for a viewer such as hiUI (needs hirobot[live]); does not "
                        "change the run's identity")
    p.add_argument("--monitor-max-side", type=int, default=None, metavar="N",
                   help="with --monitor: shrink camera frames so their longest side is at "
                        "most N pixels (default: hiRobot's LiveMonitor default)")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("merge", help="merge summaries of workers that split a suite")
    p.add_argument("summaries", nargs="+")
    p.add_argument("--wall-s", type=float, default=None, help="wall time of the whole run")
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_merge)

    p = sub.add_parser("setup", help="check the machine, build a suite's environment, fetch "
                                     "its data and run a short idle episode")
    _add_install_args(p)
    p.add_argument("--all", action="store_true", help="every suite with a manifest")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="only look: report what is missing (exit 0 ready, 1 something "
                           "missing or failed, 2 bad arguments)")
    mode.add_argument("--dry-run", action="store_true", help="print what setup would do")
    p.add_argument("--yes", "-y", action="store_true",
                   help="install without asking (without it, setup asks first; with stdin "
                        "not a terminal it only checks)")
    p.add_argument("--json", action="store_true",
                   help="print the report as JSON on stdout (logs go to stderr)")
    smoke = p.add_mutually_exclusive_group()
    smoke.add_argument("--smoke", dest="smoke", action="store_true", default=None,
                       help="run the smoke episode (default for setup, not for --check)")
    smoke.add_argument("--no-smoke", dest="smoke", action="store_false")
    p.add_argument("--hirobot", default=None, metavar="SPEC",
                   help="pip arguments for hiRobot (as for install)")
    p.add_argument("--hibench", default=None, metavar="SPEC",
                   help="pip arguments for hiBench (as for install)")
    p.set_defaults(func=_cmd_setup)

    p = sub.add_parser("install", help="build a suite's environment: upstream sources, "
                                       "pip packages, config files, assets")
    _add_install_args(p)
    p.add_argument("--all", action="store_true", help="every suite with a manifest")
    p.add_argument("--env", choices=["conda"], default="conda", help="environment kind")
    p.add_argument("--hirobot", default=None, metavar="SPEC",
                   help="pip arguments for hiRobot (default: the pinned public release; "
                        "for a checkout, \"-e /path/to/hiRobot\")")
    p.add_argument("--hibench", default=None, metavar="SPEC",
                   help="pip arguments for hiBench (default: this checkout, editable)")
    p.add_argument("--dry-run", action="store_true", help="print the steps, run nothing")
    p.set_defaults(func=_cmd_install)

    p = sub.add_parser("fetch", help="download a suite's assets into its installed environment")
    _add_install_args(p)
    p.add_argument("--dry-run", action="store_true", help="print the steps, run nothing")
    p.set_defaults(func=_cmd_fetch)

    p = sub.add_parser("status", help="show what is installed for each suite")
    p.add_argument("suites", nargs="*", help="default: every suite with a manifest")
    p.add_argument("--home", default=None,
                   help="install root (default $HIBENCH_HOME or ~/.cache/hibench)")
    p.set_defaults(func=_cmd_status)
    return parser


def _add_install_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("suites", nargs="*")
    p.add_argument("--home", default=None,
                   help="install root (default $HIBENCH_HOME or ~/.cache/hibench)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--prefix", default=None, help="conda prefix (default <home>/conda/<suite>)")
    g.add_argument("--name", default=None, help="a named conda environment instead of a prefix")


def _ask_install(cmds: list[str]) -> bool:
    print("hibench setup will run:", file=sys.stderr)
    for c in cmds:
        print("  " + c, file=sys.stderr)
    try:
        answer = input("Run these? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def _cmd_setup(args: argparse.Namespace) -> int:
    from hibench.setup import manifest as mf
    from hibench.setup import report as rp
    from hibench.setup import steps
    from hibench.setup import suite as su

    mode = "check" if args.check else "dry_run" if args.dry_run else "apply"
    try:
        ms = mf.resolve(args.suites, mf.all_manifests(), all_=args.all)
        home = steps.home_dir(args.home)
        kw = {"smoke": args.smoke, "prefix": args.prefix, "name": args.name,
              "hirobot": args.hirobot, "hibench": args.hibench, "quiet": args.json}
        if mode == "apply" and not args.yes:
            if not sys.stdin.isatty():
                print("hibench setup: stdin is not a terminal and --yes is not given: "
                      "only checking", file=sys.stderr)
                mode = "check"
            else:
                plan = su.setup(ms, home, mode="dry_run", **{**kw, "smoke": False, "quiet": True})
                cmds = rp.commands(plan)
                if cmds and not _ask_install(cmds):
                    print("hibench setup: not installing; only checking", file=sys.stderr)
                    mode = "check"
        report = su.setup(ms, home, mode=mode, **kw)
    except mf.InstallError as exc:
        if args.json:
            print(json.dumps({"tool": rp.TOOL, "schema": rp.SCHEMA, "mode": mode,
                              "ready": False, "targets": [], "error": str(exc)}))
        print(f"hibench setup: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, mf.UsageError) else 1
    return rp.main_report(report, args.json)


def _cmd_install(args: argparse.Namespace) -> int:
    from hibench.setup import install as ins
    from hibench.setup import manifest as mf
    from hibench.setup import steps

    try:
        ms = mf.resolve(args.suites, mf.all_manifests(), all_=args.all)
        return ins.install(ms, steps.home_dir(args.home), prefix=args.prefix, name=args.name,
                           hirobot=args.hirobot, hibench=args.hibench, dry_run=args.dry_run)
    except mf.InstallError as exc:
        print(f"hibench install: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, mf.UsageError) else 1


def _cmd_fetch(args: argparse.Namespace) -> int:
    from hibench.setup import install as ins
    from hibench.setup import manifest as mf
    from hibench.setup import steps

    try:
        ms = mf.resolve(args.suites, mf.all_manifests())
        return ins.fetch(ms, steps.home_dir(args.home), prefix=args.prefix, name=args.name,
                         dry_run=args.dry_run)
    except mf.InstallError as exc:
        print(f"hibench fetch: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, mf.UsageError) else 1


def _cmd_status(args: argparse.Namespace) -> int:
    from hibench.setup import install as ins
    from hibench.setup import manifest as mf
    from hibench.setup import steps

    try:
        manifests = mf.all_manifests()
        ms = mf.resolve(args.suites, manifests) if args.suites else manifests
        return ins.status(ms, steps.home_dir(args.home))
    except mf.InstallError as exc:
        print(f"hibench status: {exc}", file=sys.stderr)
        return 1


#: Exit code of ``hibench run`` stopped by SIGINT (Ctrl-C) or SIGTERM: 128 + SIGINT.
EXIT_INTERRUPTED = 130


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print(f"hibench {args.command}: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
