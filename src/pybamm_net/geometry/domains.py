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
    subdomains
        The adjacent domains that make up this one, in order; see
        :meth:`union`.
    """

    name: str
    coordinate: str = "x"
    scale: Scale = Scale.MACRO
    coord_sys: str = "cartesian"
    parent: "Domain | None" = None
    subdomains: "tuple[Domain, ...]" = ()

    def __post_init__(self):
        object.__setattr__(self, "subdomains", tuple(self.subdomains))
        if self.parent is not None and self.scale is not Scale.MICRO:
            msg = f"Domain {self.name!r} has a parent, so it must be microscale"
            raise ValueError(msg)

    @classmethod
    def particle(
        cls, name: str, coordinate: str = "r", parent: "Domain | None" = None
    ) -> "Domain":
        """Radial domain of a spherical particle, from the centre to the surface."""
        return cls(name, coordinate, Scale.MICRO, "spherical polar", parent)

    @classmethod
    def union(cls, name: str, coordinate: str, *subdomains: "Domain") -> "Domain":
        """Adjacent macroscale domains taken as one, such as the electrodes
        and the separator for the electrolyte."""
        return cls(name, coordinate, subdomains=subdomains)

    @property
    def names(self) -> list[str]:
        """The PyBaMM domain names this domain covers."""
        return [sub.name for sub in self.subdomains] or [self.name]

    @property
    def domains(self) -> dict[str, list[str]]:
        """Domains of a PyBaMM variable that lives on this domain."""
        domains = {"primary": self.names}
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
        """PyBaMM geometry entry for the interval [lower, upper] [m]. A union
        has no entry of its own: its subdomains have theirs."""
        if self.subdomains:
            msg = f"Domain {self.name!r} is a union; give the geometry of its parts"
            raise ValueError(msg)
        return {self.name: {self.spatial_variable: {"min": lower, "max": upper}}}

    def variable(self, name: str, **kwargs) -> pybamm.Variable:
        """An unknown on this domain. On a union it is the concatenation of one
        unknown per subdomain, which remain available as its ``children``."""
        if not self.subdomains:
            return pybamm.Variable(name, domains=self.domains, **kwargs)
        return pybamm.concatenation(
            *(
                sub.variable(f"{sub.name.capitalize()} {name}", **kwargs)
                for sub in self.subdomains
            )
        )

    def piecewise(self, *values: Any) -> pybamm.Symbol:
        """A field on a union that takes one value on each subdomain."""
        if len(values) != len(self.subdomains):
            msg = f"Expected {len(self.subdomains)} values, got {len(values)}"
            raise ValueError(msg)
        return pybamm.concatenation(
            *(
                pybamm.PrimaryBroadcast(value, sub.name)
                if not (isinstance(value, pybamm.Symbol) and value.domain)
                else value
                for sub, value in zip(self.subdomains, values, strict=True)
            )
        )


def sphere_specific_area(volume_fraction: Any, radius: Any):
    """Surface area of spheres of the given radius per unit volume of electrode
    [m-1], when they fill ``volume_fraction`` of it."""
    return 3 * volume_fraction / radius
