"""Representations of the geometry of a model: how its regions are realised.

A definition says which regions exist and nothing about their shape or scale.
A representation gives each of them a shape, and with it come the geometric
parameters and whatever is assumed in resolving them. These are declarations:
the equations are written when a model is built for one of them.
"""

from dataclasses import dataclass

from .definition import Region


@dataclass(frozen=True)
class SingleParticle:
    """One spherical particle in a reservoir: the smallest representation.

    * The region ``sphere`` is a sphere, resolved along its radius. The
      composition of its phase is solved for there, and its electric potential
      is taken as uniform over the particle.
    * The region ``reservoir`` is large and well mixed: its phase keeps its
      initial composition, and its potential is the reference, zero.
    * The two meet on the surface of the sphere, where the reactions between
      their phases take place.

    The potential of the particle against the reservoir is given, as a function
    of time, and the current is a result.

    Parameters
    ----------
    sphere
        The region that is a sphere.
    reservoir
        The region around it.
    """

    sphere: Region
    reservoir: Region

    def __str__(self) -> str:
        return (
            f"SingleParticle: {self.sphere} is a sphere, in a reservoir of "
            f"{self.reservoir}"
        )

    def __post_init__(self):
        for region in (self.sphere, self.reservoir):
            if not isinstance(region, Region):
                msg = f"SingleParticle needs Regions, not {region!r}"
                raise TypeError(msg)
        if self.sphere == self.reservoir:
            msg = "SingleParticle needs two different regions"
            raise ValueError(msg)
