"""Name-based registries for benchmarks and policies (mirrors hiRobot's driver registry).

Built-in benchmarks and policies register on import of :mod:`hibench`. Other
packages add theirs through entry points, loaded on the first lookup of an
unknown name::

    [project.entry-points."hibench.benchmarks"]
    mybench = "mypkg.bench:MyBenchmark"

    [project.entry-points."hibench.policies"]
    mypolicy = "mypkg.policy:MyPolicy"
"""

from __future__ import annotations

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


def get_policy(name: str) -> type[Policy]:
    """Look up a policy class by name (built-in or entry point).

    Raises:
        KeyError: If no policy is registered under ``name``.
    """
    return _POLICIES.get(name)


def make_policy(name: str, **options: Any) -> Policy:
    """Construct the policy registered under ``name`` with ``options``."""
    return get_policy(name)(**options)


def available_policies() -> list[str]:
    """Names of all registered policies, including entry-point ones."""
    return _POLICIES.names()
