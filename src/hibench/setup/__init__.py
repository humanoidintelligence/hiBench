"""Install and check suites: ``hibench install | fetch | status | setup``.

Each simulator suite that can be installed this way has a manifest
``src/hibench/benchmarks/<suite>/install.toml`` (shipped as package data). Modules:

:mod:`~hibench.setup.manifest`
    ``install.toml``: the schema, parsing and validation, finding the shipped manifests.
:mod:`~hibench.setup.shell`
    Running commands: stdin from /dev/null, no git prompt, telling a prompt from a failure.
:mod:`~hibench.setup.steps`
    Where a suite goes (``$HIBENCH_HOME``, the conda prefix) and the idempotent steps
    that build its environment and fetch its data.
:mod:`~hibench.setup.install`
    ``hibench install | fetch | status``.
:mod:`~hibench.setup.report`
    The report format shared with ``hirobot setup`` / ``hiwbc.setup``, as text or JSON.
:mod:`~hibench.setup.system`
    The read-only machine checks (GPU, EGL / OSMesa, Vulkan, disk, conda, git).
:mod:`~hibench.setup.suite`
    ``hibench setup``: one suite from the system check to a short smoke run.

Only the CLI imports this package; ``import hibench`` does not. Nothing here touches the
network or runs conda on import.
"""
