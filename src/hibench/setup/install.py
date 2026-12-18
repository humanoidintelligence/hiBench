"""``hibench install | fetch | status``.

:func:`install` builds each suite's environment and runs its asset steps
(:mod:`hibench.setup.steps`), then its ``check``; :func:`fetch` runs only the asset
steps; :func:`status` reports what is installed. Only :func:`install` and :func:`fetch`
run commands.

Exit codes of :func:`install` (shared with ``hibench setup``, ``hirobot setup``): 0 ready,
1 a step failed (:class:`~hibench.setup.manifest.InstallError`) or a ``[[manual]]`` step is
still unmet; the CLI gives 2 for bad arguments.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from hibench.setup.manifest import HOME_ENV, InstallError, Manifest, UsageError
from hibench.setup.shell import log, passes
from hibench.setup.steps import (
    Plan,
    activate_hint,
    data_steps,
    env_steps,
    fill,
    manual_met,
    placeholders,
    python_version,
    run_steps,
    smoke_hint,
    source_dir,
    source_head,
    step_env,
    target_for,
)

#: Exit code when the automatic steps are done but a manual step is unmet (it was 3
#: before the exit codes were shared with ``hirobot setup``).
EXIT_MANUAL = 1


def install(manifests: Iterable[Manifest], home: Path, prefix: str | None = None,
            name: str | None = None, hirobot: str | None = None,
            hibench: str | None = None, dry_run: bool = False) -> int:
    """Install each suite; see the module docstring for the exit codes."""
    manifests = list(manifests)
    if (prefix or name) and len(manifests) > 1:
        raise UsageError("--prefix / --name name one environment; install one suite at a time")
    plan = Plan(dry_run)
    code = 0
    for m in manifests:
        if not m.auto:
            raise InstallError(f"suite {m.suite}: hibench cannot build this environment; "
                               f"follow {m.docs}, then `hibench setup {m.suite} --check "
                               "--prefix <env>` checks it")
        t = target_for(m, home, prefix, name)
        log(f"suite {m.suite}: environment {t.prefix}, install root {home}"
            + (" (dry run)" if dry_run else ""))
        if m.note:
            log(f"suite {m.suite}: {m.note}")
        env = env_steps(m, t, plan, hirobot, hibench)
        data_steps(m, t, plan, env)
        if dry_run:
            continue
        check = fill(m.check, placeholders(m, t), shell=True)
        if not passes(check, env=env):
            raise InstallError(f"suite {m.suite}: installed, but the check fails: {check}")
        log(f"suite {m.suite}: check passes")
        unmet = [s for s in m.manual if not manual_met(s, m, t, env)]
        for s in unmet:
            log(f"suite {m.suite}: MANUAL STEP {s.name}: "
                f"{fill(s.instructions, placeholders(m, t))}")
        if unmet:
            code = EXIT_MANUAL
            continue
        log(f"suite {m.suite}: ready. Smoke test:\n    {activate_hint(t)}\n    "
            f"{smoke_hint(m)}")
    return code


def fetch(manifests: Iterable[Manifest], home: Path, prefix: str | None = None,
          name: str | None = None, dry_run: bool = False) -> int:
    """Run only the [[assets]] steps, into an environment that is already installed."""
    manifests = list(manifests)
    if (prefix or name) and len(manifests) > 1:
        raise UsageError("--prefix / --name name one environment; fetch one suite at a time")
    plan = Plan(dry_run)
    for m in manifests:
        t = target_for(m, home, prefix, name)
        if not t.python.is_file():
            raise InstallError(f"suite {m.suite}: no environment at {t.prefix}; run "
                               f"hibench install {m.suite} first")
        if not m.assets:
            log(f"suite {m.suite}: no assets to fetch")
        run_steps(m.assets, "assets", m, t, plan, step_env(t, m))
    return 0


def status_lines(m: Manifest, home: Path, prefix: str | None = None,
                 name: str | None = None) -> tuple[list[str], bool]:
    t = target_for(m, home, prefix, name, lookup=True)
    lines = [f"{m.suite}  (Python {m.python}, {t.prefix}"
             + (f", found as {t.found})" if t.found else ")")]
    ok = "ok"
    have = python_version(t.python) if t.python.is_file() else None
    good = have == m.python
    lines.append(f"  env                      {ok if good else 'missing':<8} "
                 f"{activate_hint(t) if good else ''}")
    if not good:
        lines[0] += "  -> not installed"
        return lines, False
    if t.found:  # built by the user, as setup sees it: only the manual steps and the check
        from hibench.setup.suite import adopted_env

        env = adopted_env(m, t)
        lines.append("  sources / assets / build  not checked (an environment hibench did "
                     "not build)")
        sources, assets, builds = [], [], []
    else:
        env = step_env(t, m)
        sources, assets, builds = m.sources, m.assets, m.build
    for src in sources:
        head = source_head(source_dir(src, home))
        ready = head == src.commit
        good &= ready
        state = ok if ready else ("missing" if head is None else f"at {head[:12]}")
        lines.append(f"  source {src.name:<17} {state:<8} {src.commit[:12]}")
    for s in assets:
        ready = manual_met(s, m, t, env)
        good &= ready
        size = f" ({s.size})" if s.size else ""
        lines.append(f"  assets {s.name:<17} {ok if ready else 'missing':<8}{size}")
    for s in builds:
        ready = manual_met(s, m, t, env)
        good &= ready
        lines.append(f"  build {s.name:<18} {ok if ready else 'missing'}")
    for s in m.manual:
        ready = manual_met(s, m, t, env)
        good &= ready
        lines.append(f"  manual {s.name:<17} {ok if ready else 'NOT DONE'}")
    ready = passes(fill(m.check, placeholders(m, t), shell=True), env=env)
    good &= ready
    lines.append(f"  check                    {ok if ready else 'fails'}")
    lines[0] += "  -> " + ("ready" if good else "not ready")
    return lines, good


def status(manifests: Iterable[Manifest], home: Path) -> int:
    """Print the status of every manifest; 0 if all are ready, 1 otherwise."""
    print(f"{HOME_ENV}={home}")
    all_good = True
    for m in manifests:
        lines, good = status_lines(m, home)
        all_good &= good
        print("\n".join(lines))
    return 0 if all_good else 1
