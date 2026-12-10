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
    """A one-dimensional domain: a PyBaMM domain name and its coordinate."""

    name: str
    coordinate: str = "x"
    scale: Scale = Scale.MACRO
    coord_sys: str = "cartesian"

    @property
    def spatial_variable(self) -> pybamm.SpatialVariable:
        """The coordinate of the domain."""
        return pybamm.SpatialVariable(
            self.coordinate, domain=[self.name], coord_sys=self.coord_sys
        )

    def geometry(self, lower: Any, upper: Any) -> dict:
        """PyBaMM geometry entry for the interval [lower, upper] [m]."""
        return {self.name: {self.coordinate: {"min": lower, "max": upper}}}
