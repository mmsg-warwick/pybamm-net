"""The single interface through which occupancy unknowns are created.

Mixing functions are singular at the ends of their domain (y -> 0, 1 in a
lattice, 1 - 2 y -> 0 in the electrolyte), and nothing in this library clips or
floors them. The strategy, for now, is bounded variables:

* :func:`occupancy` declares the unknown with the domain of its mixing function
  as PyBaMM bounds;
* :func:`bound_events` gives the events that stop a simulation just inside the
  bounds.

Both are needed. In PyBaMM 26.12 no time integrator enforces variable bounds
(checked for IDAKLUSolver, the solver of this library, and for the deprecated
CasadiSolver in "safe" and "fast" modes, ODE and DAE): a state crosses them
freely. Bounds are used only to reject initial
conditions outside them and, in CasadiAlgebraicSolver, as sign constraints on
the algebraic states when the bound is zero. The events are what keeps the
mixing functions from being evaluated outside their domain.

Events have to watch every value at which a mixing function is evaluated. A
value extrapolated to a boundary, such as the surface occupancy of a particle,
can leave the domain while all the values inside are still within it, and needs
events of its own.

A change of variables, if it is ever needed, replaces these two functions and
nothing else.

Where the occupancy has no gradient along the normal on a boundary, as that of
a phase with a gradient energy, its value there is that of the cell next to
it: :func:`flat_boundary_value`. Extrapolating along a line through the last
two cells is then wrong, and across an interface between two phases it leaves
the domain.

A volume fraction is in the same position: the balance of a phase divides by
it, and a layer that grows can take it to zero. :func:`closure_event` stops the
simulation before that.
"""

import pybamm

from ..geometry import Domain
from .thermodynamics import MixingFunction


def occupancy(
    name: str, mixing: MixingFunction, domain: Domain | None = None, **kwargs
) -> pybamm.Variable:
    """Occupancy unknown, bounded by the domain of its mixing function.

    ``domain`` is omitted for a variable without spatial dependence; other
    keyword arguments go to ``pybamm.Variable``.
    """
    if domain is not None:
        return domain.variable(name, bounds=mixing.domain, **kwargs)
    return pybamm.Variable(name, bounds=mixing.domain, **kwargs)


def flat_boundary_value(y: pybamm.Symbol, side: str = "right") -> pybamm.Symbol:
    """Value of ``y`` on the "left" or "right" end of its domain when its
    gradient vanishes there: that of the cell next to the end, which differs
    from the value on the end at second order in the size of the cell.

    Unlike ``pybamm.surf``, which extrapolates along a line through the last
    two cells, it stays between the values of the cells. An interface between
    two phases that reaches the boundary would otherwise be extrapolated out
    of the domain of the mixing function.
    """
    return pybamm.BoundaryValue(y, side, order="constant")


#: Default distance from the ends of the domain at which the events fire.
BOUND_MARGIN = 1e-6


def bound_events(
    name: str, y: pybamm.Symbol, mixing: MixingFunction, margin: float = BOUND_MARGIN
) -> list[pybamm.Event]:
    """Events that end a simulation when ``y`` comes within ``margin`` of the
    ends of the domain of its mixing function.

    The margin has to be positive for the solver to reach the event: at the
    end itself the mixing function is singular, and a full cell that tried to
    stop exactly there failed in the solver in a third of the combinations of
    mesh, tolerance and kinetics tried. With a margin of 1e-6 or more all of
    them stopped at the event.
    """
    lower, upper = mixing.domain
    if not 0 <= margin < (upper - lower) / 2:
        msg = f"margin must be in [0, {(upper - lower) / 2}), got {margin}"
        raise ValueError(msg)
    return [
        pybamm.Event(f"Minimum {name}", pybamm.min(y) - (lower + margin)),
        pybamm.Event(f"Maximum {name}", (upper - margin) - pybamm.max(y)),
    ]


#: Default volume fraction at which a closing pore stops the simulation.
CLOSURE_MARGIN = 1e-3


def closure_event(
    name: str, volume_fraction: pybamm.Symbol, margin: float = CLOSURE_MARGIN
) -> pybamm.Event:
    """Event that ends a simulation when ``volume_fraction`` falls to
    ``margin`` anywhere: a pore that a growing layer has all but filled. The
    balance of the phase divides by its volume fraction, so the margin has to
    be positive."""
    if not 0 < margin < 1:
        msg = f"margin must be in (0, 1), got {margin}"
        raise ValueError(msg)
    return pybamm.Event(name, pybamm.min(volume_fraction) - margin)
