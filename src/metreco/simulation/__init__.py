"""Monte Carlo PET simulation using OpenGATE 10.

OpenGATE is an optional dependency and is imported only when one of the names
below is first used, so the other modules of this package (for example
``ground_truth``) work without it.
"""

from __future__ import annotations

from importlib import import_module

from metreco.errors import BackendError

# exported name -> module that defines it
_LAZY = {
    "build_scanner": "metreco.simulation.scanner",
    "add_point_source": "metreco.simulation.sources",
    "add_cylinder_source": "metreco.simulation.sources",
    "add_line_source": "metreco.simulation.sources",
    "add_nema_topi_source": "metreco.simulation.sources",
    "add_digitizer_chain": "metreco.simulation.digitizer",
    "build_and_run": "metreco.simulation.run",
}

__all__ = list(_LAZY)


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = import_module(_LAZY[name])
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] != "opengate":
            raise
        raise BackendError(
            f'{name} needs OpenGATE: run pip install "metreco[sim]"') from error
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
