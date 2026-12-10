"""Domains and transport scales."""

from dataclasses import dataclass
from enum import Enum
from typing import Any

import pybamm


class Scale(Enum):
    """Scale on which a flux varies.

    A balance whose flux is macroscale-scaled is upscaled to a macroscopic
    balance with sources and effective tensors. A balance whose flux is
    microscale-scaled stays on the microscale and gives boundary conditions.
    """

    MACRO = "macro"
    MICRO = "micro"


@dataclass(frozen=True)
class Domain:
    """A one-dimensional domain: a PyBaMM domain name and its coordinate.

    Parameters
    ----------
    name
        PyBaMM domain name.
    coordinate
        Name of the coordinate. PyBaMM meshes identify coordinates by name, so
        each domain of a model needs its own ("x_n", "x_s", "r_n", ...).
    scale
        Whether this is a domain of the macroscale or of the microscale.
    coord_sys
        "cartesian" or "spherical polar".
    parent
        For a microscale domain, the macroscale domain at each point of which a
        copy of it sits; ``None`` for a single copy.
    """

    name: str
    coordinate: str = "x"
    scale: Scale = Scale.MACRO
    coord_sys: str = "cartesian"
    parent: "Domain | None" = None

    def __post_init__(self):
        if self.parent is not None and self.scale is not Scale.MICRO:
            msg = f"Domain {self.name!r} has a parent, so it must be microscale"
            raise ValueError(msg)

    @classmethod
    def particle(
        cls, name: str, coordinate: str = "r", parent: "Domain | None" = None
    ) -> "Domain":
        """Radial domain of a spherical particle, from the centre to the surface."""
        return cls(name, coordinate, Scale.MICRO, "spherical polar", parent)

    @property
    def domains(self) -> dict[str, list[str]]:
        """Domains of a PyBaMM variable that lives on this domain."""
        domains = {"primary": [self.name]}
        if self.parent is not None:
            domains["secondary"] = [self.parent.name]
        return domains

    @property
    def spatial_variable(self) -> pybamm.SpatialVariable:
        """The coordinate of the domain."""
        return pybamm.SpatialVariable(
            self.coordinate, domains=self.domains, coord_sys=self.coord_sys
        )

    def geometry(self, lower: Any, upper: Any) -> dict:
        """PyBaMM geometry entry for the interval [lower, upper] [m]."""
        return {self.name: {self.spatial_variable: {"min": lower, "max": upper}}}


def sphere_specific_area(volume_fraction: Any, radius: Any):
    """Surface area of spheres of the given radius per unit volume of electrode
    [m-1], when they fill ``volume_fraction`` of it."""
    return 3 * volume_fraction / radius
