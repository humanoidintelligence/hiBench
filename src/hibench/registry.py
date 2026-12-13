"""Name-based registries for benchmarks and policies (mirrors hiRobot's driver registry).

Built-in benchmarks and policies register on import of :mod:`hibench`. Other
packages add theirs through entry points, loaded on the first lookup of an
unknown name::

    [project.entry-points."hibench.benchmarks"]
    mybench = "mypkg.bench:MyBenchmark"

    [project.entry-points."hibench.policies"]
    mypolicy = "mypkg.policy:MyPolicy"

A policy can also be named by where its class lives, without registering it:
``path/to/file.py:ClassName`` loads the file, ``pkg.module:ClassName`` imports
the module (see :func:`get_policy`). Method repos keep their hiBench glue as such
a script outside their core package.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
from importlib.metadata import entry_points
from typing import Any, Callable, Generic, TypeVar

from hibench.benchmark import Benchmark
from hibench.policy import Policy

T = TypeVar("T")


class _Registry(Generic[T]):
    def __init__(self, kind: str, base: type, group: str) -> None:
        self.kind = kind
        self.base = base
        self.group = group
        self._classes: dict[str, type[T]] = {}
        self._entry_points_loaded = False

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def decorator(cls: type[T]) -> type[T]:
            if not (isinstance(cls, type) and issubclass(cls, self.base)):
                raise TypeError(f"{cls!r} must be a subclass of {self.base.__name__}.")
            if name in self._classes:
                raise ValueError(f"{self.kind} {name!r} already registered as "
                                 f"{self._classes[name].__name__}.")
            cls.name = name  # type: ignore[attr-defined]
            self._classes[name] = cls
            return cls

        return decorator

    def _load_entry_points(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        eps = entry_points()
        group = eps.select(group=self.group) if hasattr(eps, "select") else eps.get(self.group, [])
        for ep in group:
            if ep.name in self._classes:
                continue
            cls = ep.load()
            if ep.name not in self._classes:  # importing it may have registered it
                self.register(ep.name)(cls)

    def get(self, name: str) -> type[T]:
        if name not in self._classes:
            self._load_entry_points()
        if name not in self._classes:
            raise KeyError(f"Unknown {self.kind} {name!r}. Available: {self.names()}")
        return self._classes[name]

    def names(self) -> list[str]:
        self._load_entry_points()
        return sorted(self._classes)


_BENCHMARKS: _Registry[Benchmark] = _Registry("benchmark", Benchmark, "hibench.benchmarks")
_POLICIES: _Registry[Policy] = _Registry("policy", Policy, "hibench.policies")


def register_benchmark(name: str) -> Callable[[type[Benchmark]], type[Benchmark]]:
    """Class decorator that registers a :class:`~hibench.benchmark.Benchmark`.

    Raises:
        ValueError: If ``name`` is taken.
        TypeError: If the class is not a ``Benchmark`` subclass.
    """
    return _BENCHMARKS.register(name)


def get_benchmark(name: str) -> type[Benchmark]:
    """Look up a benchmark class by name (built-in or entry point).

    Raises:
        KeyError: If no benchmark is registered under ``name``.
    """
    return _BENCHMARKS.get(name)


def make_benchmark(name: str, **options: Any) -> Benchmark:
    """Construct the benchmark registered under ``name`` with ``options``."""
    return get_benchmark(name)(**options)


def available_benchmarks() -> list[str]:
    """Names of all registered benchmarks, including entry-point ones."""
    return _BENCHMARKS.names()


def register_policy(name: str) -> Callable[[type[Policy]], type[Policy]]:
    """Class decorator that registers a :class:`~hibench.policy.Policy`.

    Raises:
        ValueError: If ``name`` is taken.
        TypeError: If the class is not a ``Policy`` subclass.
    """
    return _POLICIES.register(name)


#: Hints for names a method repo used to register through an entry point.
_MOVED_POLICIES = {
    "hivla": "hiVLA's examples/benchmark/hibench_policy.py:HiVlaPolicy",
    "hiagent": "hiAgent's examples/benchmark/hibench_policy.py:HiAgentPolicy",
}

#: What a method's glue script needs installed in the benchmark's environment.
_METHOD_CLIENTS = {
    "hivla": "hivla[client]",
    "hiagent": "hiagent with hirobot[mcp]",
}


def is_policy_path(spec: str) -> bool:
    """Whether ``spec`` names a class by file or module (``X:Class``), not by registry name."""
    return ":" in spec


def get_policy(name: str) -> type[Policy]:
    """Look up a policy class by registry name, file path or module path.

    - ``name``: a built-in or entry-point policy.
    - ``path/to/file.py:ClassName``: the file is loaded as a module (a relative
      path is taken from the working directory, ``~`` is expanded). The part
      before the last ``:`` is a file when it ends in ``.py``. POSIX paths only:
      a Windows drive letter is not handled.
    - ``pkg.module:ClassName``: the module is imported normally.

    ``ClassName`` may be dotted (``Outer.Inner``). A class loaded by path is not
    registered: the run identity uses its own :attr:`~Policy.name`, or the class
    name when that is empty. Loading one file twice returns the same class. The
    module is named ``_hibench_policy_<hash of the resolved path>``, so it never
    shadows a module on ``sys.path``; the file's own imports resolve as usual.

    Raises:
        KeyError: If no policy is registered under ``name``.
        ValueError: If ``name`` has an empty path or class part.
        FileNotFoundError: If the file does not exist.
        ModuleNotFoundError: If the module cannot be imported. When a file imports
            a missing ``hivla`` or ``hiagent``, the message names the client to install.
        AttributeError: If the file or module has no such class.
        TypeError: If the object found is not a ``Policy`` subclass.
    """
    if is_policy_path(name):
        return _load_policy_class(name)
    try:
        return _POLICIES.get(name)
    except KeyError as e:
        hint = (". A policy outside the registry is named by path: "
                "--policy path/to/file.py:ClassName or pkg.module:ClassName")
        if name in _MOVED_POLICIES:
            hint += f" ({name} is now {_MOVED_POLICIES[name]})"
        raise KeyError(e.args[0] + hint) from None


def _load_policy_class(spec: str) -> type[Policy]:
    where, _, attr = spec.rpartition(":")
    if not where or not attr:
        raise ValueError(f"policy {spec!r}: expected path/to/file.py:ClassName "
                         "or pkg.module:ClassName")
    module = _load_file(where) if where.endswith(".py") else importlib.import_module(where)
    obj: Any = module
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise AttributeError(f"policy {spec!r}: {where} has no {attr!r}") from None
    if not (isinstance(obj, type) and issubclass(obj, Policy)):
        raise TypeError(f"policy {spec!r}: {obj!r} is not a subclass of hibench.policy.Policy")
    return obj


def _load_file(path: str) -> Any:
    real = os.path.realpath(os.path.expanduser(path))
    if not os.path.isfile(real):
        raise FileNotFoundError(f"policy file not found: {path}")
    mod_name = "_hibench_policy_" + hashlib.sha1(real.encode()).hexdigest()[:16]
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, real)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load policy file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module  # before exec: dataclasses and pickle look it up
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as e:
        del sys.modules[mod_name]
        client = _METHOD_CLIENTS.get((e.name or "").split(".")[0])
        if client is None:
            raise
        raise ModuleNotFoundError(f"policy file {path} imports {e.name!r}, which is not installed "
                                  f"here; install {client} in the benchmark's environment",
                                  name=e.name) from e
    except BaseException:
        del sys.modules[mod_name]
        raise
    return module


def make_policy(name: str, **options: Any) -> Policy:
    """Construct the policy named by ``name`` (see :func:`get_policy`) with ``options``.

    For a policy named by path, ``name`` is kept on the instance as
    :attr:`~Policy.source` and recorded in the run's ``meta["policy_source"]``.
    """
    policy = get_policy(name)(**options)
    if is_policy_path(name):
        policy.source = name
    return policy


def available_policies() -> list[str]:
    """Names of all registered policies, including entry-point ones."""
    return _POLICIES.names()
