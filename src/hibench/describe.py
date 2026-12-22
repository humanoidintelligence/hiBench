"""``hibench describe``: what a suite is, as JSON a launcher can read (schema :data:`SCHEMA`).

One entry per suite: the robot (from the driver's :class:`~hirobot.Embodiment`, built
without connecting, so no simulator is imported), the simulator, the action modes, the
tasks and their trials, the option a task list depends on (:data:`VARIANTS`), whether the
suite's environment is ready on this machine and the ``hibench run`` arguments of one
episode.

A value hiBench does not know is ``null``, never a guess.
"""

from __future__ import annotations

import json
from typing import Any

from hibench.registry import make_benchmark
from hibench.runner import TRACKS, check_track, step_budget

#: Layout of the ``describe`` output; +1 when a field changes meaning or goes away.
SCHEMA = 1

#: Suite -> its simulator (the physics the suite's world runs in).
SIMULATORS = {
    "adroit": "mujoco",
    "behavior": "isaacsim",
    "bigym": "mujoco",
    "egobench": "isaacsim",
    "handson": "isaacsim",
    "humanoiddojo": "mujoco",
    "libero": "robosuite",
    "libero_mem": "robosuite",
    "libero_plus": "robosuite",
    "libero_pro": "robosuite",
    "locoman": "mujoco",
    "locomanilab": "robosuite",
    "metaworld": "mujoco",
    "reach": "mujoco",
    "robocasa": "robosuite",
    "robocasa365": "robosuite",
    "robodojo": "isaacsim",
    "robotwin": "sapien",
    "domino": "sapien",
    "vla_arena": "robosuite",
    "vln_ce": "habitat",
}

#: Suite -> the benchmark option its task list (or its robot's action space) depends on:
#: ``(option, values, default, changes_tasks)``. ``describe <suite> -o <option>=X`` gives
#: that variant.
VARIANTS: dict[str, tuple[str, tuple[str, ...], str, bool]] = {
    "libero": ("suite", ("libero_spatial", "libero_object", "libero_goal", "libero_10",
                         "libero_90"), "libero_spatial", True),
    "locomanilab": ("wbc", ("sonic", "heft", "amo"), "sonic", False),
}

#: The ``hibench run`` arguments of one episode, ``{task}`` and ``{trial}`` to fill in. The
#: caller adds ``--policy``, ``--out`` and ``--monitor``. The step budget is the track's
#: (``describe --track agent`` adds ``--track agent``); no wall-clock limit is added.
ONE_EPISODE = ["--tasks", "{task}", "--trials", "1", "--first-trial", "{trial}"]


def describe(suite: str, options: dict[str, Any] | None = None,
             ready: bool = True, track: str = "standard") -> dict[str, Any]:
    """The description of ``suite`` under ``options`` (one entry of the JSON).

    ``ready=False`` skips the environment check (it runs the manifest's check command, a
    few seconds per suite) and reports ``ready: null``. ``track`` gives that track's step
    budgets in ``tasks[].max_steps`` and adds ``--track`` to ``one_episode``; ``tracks``
    lists every track's step factor either way.
    """
    check_track(track)
    options = dict(options or {})
    bench = make_benchmark(suite, **options)
    tasks = bench.tasks()
    entry: dict[str, Any] = {
        "suite": suite,
        "options": options,
        "simulator": SIMULATORS.get(suite),
        "robot": _robot(bench, tasks),
        "provides_robot": bench.provides_robot,
        "variants": _variants(suite, options, bench, tasks),
        "tasks": [{"id": t.task_id, "name": t.name, "instruction": t.instruction,
                   "trials": t.trials, "max_steps": step_budget(bench, t, track=track),
                   "max_wall_s": t.max_wall_s or None, "assets": bench.task_assets(t)}
                  for t in tasks],
        # A trial index below this is valid for every task; each task's own count is in
        # tasks[].trials (RoboDojo runs 25 or 50).
        "trials": min((t.trials for t in tasks), default=0),
        "one_episode": list(ONE_EPISODE) + (["--track", track] if track != "standard" else []),
        "tracks": {name: {"step_factor": factor} for name, factor in TRACKS.items()},
        "ready": readiness(suite) if ready else None,
    }
    if track != "standard":
        entry["track"] = track
    return entry


def describe_all(ready: bool = True, track: str = "standard") -> list[dict[str, Any]]:
    """Every registered suite under its default options; a suite that fails says why."""
    from hibench.registry import available_benchmarks

    out = []
    for name in available_benchmarks():
        try:
            out.append(describe(name, ready=ready, track=track))
        except Exception as exc:  # noqa: BLE001 - one broken suite must not hide the rest
            out.append({"suite": name, "error": f"{type(exc).__name__}: {exc}"})
    return out


def _variants(suite: str, options: dict[str, Any], bench: Any,
              tasks: list) -> dict[str, Any] | None:
    """The suite's variant option, with ``robots``: each value's robot (as ``robot``)."""
    spec = VARIANTS.get(suite)
    if spec is None:
        return None
    option, values, default, changes_tasks = spec
    current = str(options.get(option, default))
    robots: dict[str, Any] = {}
    for value in values:
        if value == current:
            robots[value] = _robot(bench, tasks)
            continue
        try:
            other = make_benchmark(suite, **{**options, option: value})
            robots[value] = _robot(other, other.tasks())
        except Exception:  # noqa: BLE001 - one variant that cannot be built is null
            robots[value] = None
    return {"option": option, "values": list(values), "default": default,
            "current": current, "changes_tasks": changes_tasks, "robots": robots}


def _robot(bench: Any, tasks: list) -> dict[str, Any] | None:
    """The robot of the suite's first task, read from the unconnected driver."""
    if not bench.provides_robot or not tasks:
        return None
    try:
        robot = bench.make_robot(tasks[0])
        emb = robot.embodiment
        modes = [m.value for m in robot.action_modes]
    except Exception:  # noqa: BLE001 - a driver that needs its simulator to say
        return None
    return {
        "name": emb.name,
        "kind": emb.kind.value,
        "dofs": len(emb.joints),
        "joints": [j.name for j in emb.joints],
        "floating_base": emb.floating_base,
        "end_effectors": [{"name": e.name, "gripper": e.has_gripper}
                          for e in emb.end_effectors],
        "cameras": [{"name": c.name, "width": c.width, "height": c.height}
                    for c in emb.cameras],
        "control_hz": emb.control_hz,
        "action_modes": modes,
    }


def readiness(suite: str) -> dict[str, Any]:
    """Whether ``suite``'s environment is ready here: ``hibench setup <suite> --check``.

    ``env`` is the conda environment that runs the suite, found the way ``setup`` and
    ``status`` find it (``$HIBENCH_ENV_<SUITE>``, ``$HIBENCH_HOME/conda/<suite>``, a conda
    env named ``hibench-<suite>``): its name, or its prefix when it has none. ``python`` is
    its interpreter, the one to run ``python -m hibench.cli run`` with; ``null`` when the
    environment does not exist. A suite with no install manifest reports ``ok: null``.
    """
    from hibench.setup import manifest as mf
    from hibench.setup import steps
    from hibench.setup import suite as su
    from hibench.setup.report import READY

    out: dict[str, Any] = {"ok": None, "reason": "", "env": None, "prefix": None,
                           "python": None, "missing": []}
    try:
        ms = mf.resolve([suite], mf.all_manifests())
    except mf.InstallError:
        out["reason"] = f"no install manifest for {suite}: hibench cannot check it"
        return out
    home = steps.home_dir()
    try:
        target = steps.target_for(ms[0], home, lookup=True)
        report = su.setup(ms, home, mode="check", smoke=False, quiet=True)
    except mf.InstallError as exc:
        out.update(ok=False, reason=str(exc))
        return out
    rep = report["targets"][0]
    missing = [i for i in rep["items"] if i["required"] and i["status"] not in READY]
    out.update(
        ok=bool(rep["ready"]),
        reason="; ".join(f"{i['name']}: {i.get('how') or i.get('reason') or i['status']}"
                         for i in missing),
        env=target.named or rep["path"], prefix=rep["path"], python=rep["python"],
        missing=[i["name"] for i in missing])
    return out


def format_entry(e: dict[str, Any]) -> str:
    """The text form of one entry (``hibench describe`` without ``--json``)."""
    if "error" in e:
        return f"{e['suite']}: {e['error']}"
    lines = [f"{e['suite']} ({e['simulator'] or 'simulator unknown'})"]
    r = e["robot"]
    if r:
        ees = ", ".join(x["name"] for x in r["end_effectors"]) or "none"
        cams = ", ".join(x["name"] for x in r["cameras"]) or "none"
        lines.append(f"  robot {r['name']}: {r['kind']}, {r['dofs']} joints, end effectors "
                     f"{ees}, cameras {cams}, action modes {', '.join(r['action_modes'])}")
    v = e["variants"]
    if v:
        lines.append(f"  variants: -o {v['option']}= {' / '.join(v['values'])} "
                     f"(default {v['default']}, this is {v['current']})")
    lines.append(f"  tasks: {len(e['tasks'])}")
    if e.get("track"):
        lines.append(f"  track {e['track']}: step budgets x{e['tracks'][e['track']]['step_factor']}")
    rd = e["ready"]
    if rd is not None:
        state = {True: "ready", False: "not ready", None: "unknown"}[rd["ok"]]
        lines.append(f"  here: {state}" + (f" ({rd['env']})" if rd["env"] else "")
                     + (f": {rd['reason']}" if rd["reason"] else ""))
    return "\n".join(lines)


def to_json(entries: list[dict[str, Any]]) -> str:
    return json.dumps({"tool": "hibench describe", "schema": SCHEMA, "suites": entries},
                      indent=2)
