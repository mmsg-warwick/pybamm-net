"""Representations of the geometry of a model: how its regions are realised.

A definition says which regions exist and nothing about their shape or scale.
A representation gives each of them a shape, and with it come the geometric
parameters and whatever is assumed in resolving them. These are declarations:
the equations are written when a model is built for one of them.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from .definition import Region, Species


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


@dataclass(frozen=True)
class Bruggeman:
    """The Bruggeman rule for the effective transport properties of a phase
    that fills the fraction eps of a layer: they are those of the phase times
    eps ** b. The exponent b is a parameter for each layer and phase."""

    def __str__(self) -> str:
        return "Bruggeman"


@dataclass(frozen=True)
class PorousStack:
    """Porous layers stacked along one coordinate, between two current
    collectors: the electrodes and the separator of a cell.

    * The region ``pores`` runs through every layer and is resolved along the
      stack. Its phase fills a fraction of each layer, the porosity.
    * Each region of ``spheres`` is a population of spherical particles in one
      layer, with a particle at every point of it, resolved along its radius.
      Its phase fills a fraction of the layer, and meets the phase of the pores
      on the surface of the particles, where their reactions take place.
    * Each region of ``shells`` is a layer on the particles of a region of
      ``spheres``, resolved across its thickness at every point of the layer
      of the stack: a spherical shell around each particle. Its phase meets
      the phase of the particle on its inner face and the phase of the pores
      on its outer face, and the particle no longer meets the pores. Its
      thickness is an unknown: the shell grows into the pores when a reaction
      on its outer face makes a species that carries its volume, and it is
      resolved on a coordinate that follows its outer face.
    * A species in ``uniform_in_particle`` is taken to have a potential that
      does not vary within a particle, only along the stack: it is conducted
      through the layer from particle to particle. The electrons of an active
      material are the usual case.
    * Transport along the stack is slowed by the microstructure, by the rule
      ``effective``.
    * The terminals of the model sit at the two ends of the stack.

    The geometric parameters are named after the layers and the regions: the
    thickness and the porosity of a layer, the volume fraction and the radius
    of its particles, the initial thickness of a shell, the exponents of the
    rule, and the area of the stack. The porosity of a layer is the one it has
    with its shells at their initial thickness.

    Parameters
    ----------
    layers
        The names of the layers, in order along the stack.
    pores
        The region that runs through all of them.
    spheres
        The regions that are spheres, each with the name of its layer.
    effective
        The rule for effective properties.
    uniform_in_particle
        The species whose potential is uniform within a particle.
    shells
        The regions that are shells, each with the region of spheres that it
        is on.
    """

    layers: tuple[str, ...]
    pores: Region
    spheres: Mapping[Region, str]
    effective: Bruggeman = field(default_factory=Bruggeman)
    uniform_in_particle: tuple[Species, ...] = ()
    shells: Mapping[Region, Region] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.layers, str):
            msg = f"layers are the names of the layers in order, not {self.layers!r}"
            raise TypeError(msg)
        object.__setattr__(self, "layers", tuple(self.layers))
        object.__setattr__(self, "spheres", dict(self.spheres))
        object.__setattr__(self, "uniform_in_particle", tuple(self.uniform_in_particle))
        object.__setattr__(self, "shells", dict(self.shells))
        if not self.layers:
            msg = "A PorousStack needs at least one layer"
            raise ValueError(msg)
        if len(set(self.layers)) != len(self.layers):
            msg = f"The layers of a PorousStack need different names: {self.layers}"
            raise ValueError(msg)
        for region in (self.pores, *self.spheres, *self.shells):
            if not isinstance(region, Region):
                msg = f"PorousStack needs Regions, not {region!r}"
                raise TypeError(msg)
        if self.pores in self.spheres:
            msg = f"Region {self.pores.name!r} cannot be both the pores and spheres"
            raise ValueError(msg)
        for region, layer in self.spheres.items():
            if layer not in self.layers:
                msg = (
                    f"Region {region.name!r} is in layer {layer!r}, which is not "
                    f"one of {self.layers}"
                )
                raise ValueError(msg)
        placed = list(self.spheres.values())
        for layer in placed:
            if placed.count(layer) > 1:
                msg = f"Layer {layer!r} has more than one region of spheres"
                raise ValueError(msg)
        for region, on in self.shells.items():
            if region == self.pores or region in self.spheres:
                msg = f"Region {region.name!r} cannot be a shell and something else"
                raise ValueError(msg)
            if on not in self.spheres:
                name = getattr(on, "name", on)
                msg = (
                    f"Region {region.name!r} is a shell on {name!r}, which is not "
                    "one of the regions of spheres"
                )
                raise ValueError(msg)
        covered = list(self.shells.values())
        for on in covered:
            if covered.count(on) > 1:
                msg = f"Region {on.name!r} has more than one shell"
                raise ValueError(msg)
        if not isinstance(self.effective, Bruggeman):
            msg = f"effective is a rule such as Bruggeman(), not {self.effective!r}"
            raise TypeError(msg)
        for species in self.uniform_in_particle:
            if not isinstance(species, Species):
                msg = f"uniform_in_particle takes Species, not {species!r}"
                raise TypeError(msg)

    def region_in(self, layer: str) -> Region | None:
        """The region of spheres in a layer, if it has one."""
        for region, name in self.spheres.items():
            if name == layer:
                return region
        return None

    def shell_on(self, spheres: Region) -> Region | None:
        """The region that is a shell on a region of spheres, if it has one."""
        for region, on in self.shells.items():
            if on == spheres:
                return region
        return None

    def __str__(self) -> str:
        lines = [f"PorousStack: {', '.join(self.layers)}"]
        lines.append(f"  {self.pores}: through every layer")
        lines += [
            f"  {region}: spheres in the {layer}"
            for region, layer in self.spheres.items()
        ]
        lines += [f"  {region}: a shell on {on}" for region, on in self.shells.items()]
        if self.uniform_in_particle:
            uniform = ", ".join(str(species) for species in self.uniform_in_particle)
            lines.append(f"  uniform within a particle: the potential of {uniform}")
        lines.append(f"  effective properties: {self.effective}")
        return "\n".join(lines)
