"""The single interface through which occupancy unknowns are created.

Mixing functions are singular at the ends of their domain (y -> 0, 1 in a
lattice, 1 - 2 y -> 0 in the electrolyte), and nothing in this library clips or
floors them. The strategy, for now, is bounded variables:

* :func:`occupancy` declares the unknown with the domain of its mixing function
  as PyBaMM bounds;
* :func:`bound_events` gives the events that stop a simulation at the bounds.

Both are needed. In PyBaMM 26.12 no time integrator enforces variable bounds
(checked for IDAKLUSolver, the solver of this library, and for the deprecated
CasadiSolver in "safe" and "fast" modes, ODE and DAE): a state crosses them
freely. Bounds are used only to reject initial
conditions outside them and, in CasadiAlgebraicSolver, as sign constraints on
the algebraic states when the bound is zero. The events are what keeps the
mixing functions from being evaluated outside their domain.

A change of variables, if it is ever needed, replaces these two functions and
nothing else.
"""

import pybamm

from ..geometry import Domain
from .thermodynamics import MixingFunction


def occupancy(
    name: str, mixing: MixingFunction, domain: Domain | None = None, **kwargs
) -> pybamm.Variable:
    """Occupancy unknown, bounded by the domain of its mixing function.

    ``domain`` is omitted for a variable without spatial dependence; other
    keyword arguments (such as ``auxiliary_domains``) go to ``pybamm.Variable``.
    """
    if domain is not None:
        kwargs["domain"] = [domain.name]
    return pybamm.Variable(name, bounds=mixing.domain, **kwargs)


def bound_events(
    name: str, y: pybamm.Symbol, mixing: MixingFunction, margin: float = 0.0
) -> list[pybamm.Event]:
    """Events that end a simulation when ``y`` comes within ``margin`` of the
    ends of the domain of its mixing function."""
    lower, upper = mixing.domain
    if not 0 <= margin < (upper - lower) / 2:
        msg = f"margin must be in [0, {(upper - lower) / 2}), got {margin}"
        raise ValueError(msg)
    return [
        pybamm.Event(f"Minimum {name}", pybamm.min(y) - (lower + margin)),
        pybamm.Event(f"Maximum {name}", (upper - margin) - pybamm.max(y)),
    ]
