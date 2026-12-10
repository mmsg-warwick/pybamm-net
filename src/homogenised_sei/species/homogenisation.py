"""The homogenisation rule: what an interface does to the balance of a phase.

An interface exchanges the mobile species of a phase at a rate given per unit
interface area. How that enters the balance of the phase depends only on the
scale of its flux, which is why there are no separate micro and macro models:

* microscale-scaled flux (a balance of the first kind): the balance stays on
  the microscale and the exchange is its boundary condition, N.n = J;
* macroscale-scaled flux (a balance of the second kind): the balance is
  upscaled and the exchange becomes the volumetric source -a J, with a the
  interface area per unit volume.
"""

from dataclasses import dataclass
from typing import Any

from ..geometry import Scale
from .declarations import Phase

SIDES = ("left", "right")


@dataclass(frozen=True)
class Exchange:
    """Exchange of the mobile species of a phase through an interface.

    Parameters
    ----------
    outward_flux
        Molar flux J leaving the phase, per unit interface area [mol.m-2.s-1].
    specific_area
        Interface area per unit volume of the macroscale domain [m-1]. Needed
        when the balance is upscaled.
    side
        Boundary of the microscale domain on which the interface sits. Used
        when the balance stays on the microscale.
    """

    outward_flux: Any
    specific_area: Any = None
    side: str = "right"

    def __post_init__(self):
        if self.side not in SIDES:
            msg = f"side must be one of {SIDES}, got {self.side!r}"
            raise ValueError(msg)


def homogenise(
    phase: Phase, exchanges: tuple[Exchange, ...], *, charge: bool = False
) -> tuple[Any, dict]:
    """Apply the homogenisation rule to the exchanges of ``phase``.

    Returns the volumetric source [mol.m-3.s-1] and the outward fluxes through
    the boundaries of the domain [mol.m-2.s-1], keyed by side. One of the two
    is empty, according to the scale of the phase. With ``charge`` the
    exchanges are current densities [A.m-2] and the scale is that of the
    current of the phase.
    """
    scale = phase.charge_scale if charge else phase.scale
    source = 0.0
    boundary_fluxes: dict[str, Any] = {}
    for exchange in exchanges:
        if scale is Scale.MICRO:
            boundary_fluxes[exchange.side] = (
                boundary_fluxes.get(exchange.side, 0.0) + exchange.outward_flux
            )
        else:
            if exchange.specific_area is None:
                msg = (
                    f"Phase {phase.name!r} is upscaled, so its exchanges need a "
                    "specific area"
                )
                raise ValueError(msg)
            source = source - exchange.specific_area * exchange.outward_flux
    return source, boundary_fluxes
