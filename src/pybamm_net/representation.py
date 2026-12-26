"""Representations of a model: how its phases are resolved.

A definition says which phases are in which layer and which of them meet, and
nothing about shapes or scales. A representation says how each phase is
resolved: the idealised microstructure it is given, and the scale on which
each of its species moves. With it come the geometric parameters. These are
declarations: the equations are written when a model is built for one.

That lithium moves within a particle and not from one particle to the next,
and that electrons are conducted through a layer at a potential that does not
vary within a particle, is the regime in which the scales separate. It is not
assumed: it is stated here, species by species. A model that resolved the
microstructure would need no such statement, and a multiscale model in three
dimensions would need the same one as the model in one.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from .definition import BulkLayer, Phase, Species, Stack


def _species(owner: str, scale: str, species) -> tuple[Species, ...]:
    if isinstance(species, Species):
        msg = f"{owner} takes the species of a scale as a list, such as [{species}]"
        raise TypeError(msg)
    species = tuple(species)
    for one in species:
        if not isinstance(one, Species):
            msg = f"{owner} takes Species on its {scale}scale, not {one!r}"
            raise TypeError(msg)
    if len(set(species)) != len(species):
        msg = f"{owner} names a species twice on its {scale}scale"
        raise ValueError(msg)
    return species


@dataclass(frozen=True)
class Resolution:
    """How a phase is resolved: on which scale each of its species moves.

    Parameters
    ----------
    micro
        The species that move on the microscale: within one particle, or
        across one shell, and not from one to the next.
    macro
        The species that move on the macroscale: through the layer. Within a
        particle or a shell they are uniform, and so is their potential.
    """

    micro: tuple[Species, ...] = ()
    macro: tuple[Species, ...] = ()
    #: Whether the phase has a microscale at all.
    has_microscale = True

    def __post_init__(self):
        owner = type(self).__name__
        object.__setattr__(self, "micro", _species(owner, "micro", self.micro))
        object.__setattr__(self, "macro", _species(owner, "macro", self.macro))
        if self.micro and not self.has_microscale:
            msg = f"{owner} has no microscale for {self.micro[0]} to move on"
            raise ValueError(msg)

    def scales(self, species: Species) -> tuple[str, ...]:
        """The scales on which a species moves."""
        return tuple(
            scale for scale in ("micro", "macro") if species in getattr(self, scale)
        )

    def __str__(self) -> str:
        stated = [
            f"{scale}: {', '.join(str(species) for species in getattr(self, scale))}"
            for scale in ("micro", "macro")
            if getattr(self, scale)
        ]
        return f"{type(self).__name__}({'; '.join(stated)})"


@dataclass(frozen=True)
class Spheres(Resolution):
    """The phase is resolved as spherical particles, one at every point of
    its layer, along their radius."""


@dataclass(frozen=True)
class Shells(Resolution):
    """The phase is resolved as a spherical shell around each particle of the
    phase of spheres that it meets, across its thickness. Its inner face is
    its interface with the particles, and its outer face its interface with
    the phase beyond. Its thickness is an unknown."""


@dataclass(frozen=True)
class EffectiveMedium(Resolution):
    """The microstructure of the phase is not resolved: it has fields on the
    macroscale only, and its transport through a layer is slowed by the rule
    for effective properties."""

    has_microscale = False


@dataclass(frozen=True)
class Bruggeman:
    """The Bruggeman rule for the effective transport properties of a phase
    that fills the fraction eps of a layer: they are those of the phase times
    eps ** b. The exponent b is a parameter for each layer and phase."""

    def __str__(self) -> str:
        return "Bruggeman"


@dataclass(frozen=True)
class ResolvedStack:
    """A :class:`Multiscale` representation applied to a geometry: the role
    of every phase, which is what a model is built from."""

    layers: tuple[str, ...]
    pores: Phase
    spheres: dict[Phase, str]
    shells: dict[Phase, Phase]
    effective: Bruggeman
    resolution: dict[Phase, Resolution]

    def spheres_in(self, layer: str) -> Phase | None:
        """The phase of spheres in a layer, if it has one."""
        for phase, name in self.spheres.items():
            if name == layer:
                return phase
        return None

    def shell_on(self, spheres: Phase) -> Phase | None:
        """The phase that is a shell on a phase of spheres, if it has one."""
        for phase, on in self.shells.items():
            if on == spheres:
                return phase
        return None

    def __str__(self) -> str:
        lines = ["Multiscale, with the macroscale along the stack"]
        for phase, resolution in self.resolution.items():
            line = f"  {phase}: {resolution}"
            if phase in self.spheres:
                line += f", in the {self.spheres[phase]}"
            if phase in self.shells:
                line += f", on the spheres of {self.shells[phase]}"
            lines.append(line)
        lines.append(f"  effective properties: {self.effective}")
        return "\n".join(lines)


def _not_built(what: str) -> NotImplementedError:
    return NotImplementedError(f"{what} is not built yet")


@dataclass(frozen=True)
class Multiscale:
    """A model on two scales: the macroscale of the layers, and the microscale
    of the phases that are resolved inside.

    Each phase of the geometry has one entry, which says how it is resolved
    and on which scale each of its species moves: :class:`Spheres`,
    :class:`Shells` or :class:`EffectiveMedium`. A species that moves must
    have a scale, and one that does not move has none.

    What is built: the macroscale in one dimension, along the stack, with the
    terminals at its two ends; one phase that is an effective medium, in every
    layer; at most one phase of spheres in a layer, whose guest moves within
    a sphere and whose charge carrier through the layer; and at most one phase
    of shells on them, whose carriers move across the shell.

    The geometric parameters are named after the layers and the phases: the
    thickness and the porosity of a layer, the volume fraction and the radius
    of its particles, the initial thickness of a shell, the exponents of the
    rule, and the area of the stack. The porosity of a layer is the one it has
    with its shells at their initial thickness.

    Parameters
    ----------
    resolution
        How each phase is resolved.
    macroscale
        How the macroscale is resolved: "1D", along the stack.
    effective
        The rule for the effective properties of a phase in a layer.
    """

    resolution: Mapping[Phase, Resolution]
    macroscale: str = "1D"
    effective: Bruggeman = field(default_factory=Bruggeman)

    def __post_init__(self):
        if not isinstance(self.resolution, Mapping):
            msg = (
                "Multiscale takes how each phase is resolved, such as "
                f"{{graphite: Spheres(micro=[Li], macro=[e])}}; got {self.resolution!r}"
            )
            raise TypeError(msg)
        object.__setattr__(self, "resolution", dict(self.resolution))
        for phase, resolution in self.resolution.items():
            if not isinstance(phase, Phase):
                msg = f"Multiscale resolves Phases, not {phase!r}"
                raise TypeError(msg)
            if not isinstance(resolution, Resolution):
                msg = (
                    f"Phase {phase.name!r} is resolved as Spheres, Shells or an "
                    f"EffectiveMedium, not {resolution!r}"
                )
                raise TypeError(msg)
            for species in (*resolution.micro, *resolution.macro):
                if species not in phase:
                    msg = (
                        f"{resolution} names {species.name!r}, which is not a "
                        f"species of phase {phase.name!r}"
                    )
                    raise ValueError(msg)
        if not isinstance(self.effective, Bruggeman):
            msg = f"effective is a rule such as Bruggeman(), not {self.effective!r}"
            raise TypeError(msg)
        if self.macroscale != "1D":
            raise _not_built(f"A macroscale resolved as {self.macroscale!r}, not '1D',")

    def __hash__(self) -> int:
        return hash((tuple(self.resolution.items()), self.macroscale, self.effective))

    def resolve(self, geometry: Stack) -> ResolvedStack:
        """The role of every phase of a geometry, checked against what is
        built."""
        resolution = self.resolution
        missing = [phase.name for phase in geometry.phases if phase not in resolution]
        if missing:
            msg = (
                f"Multiscale does not say how {', '.join(missing)} is resolved: "
                "as Spheres, Shells or an EffectiveMedium"
            )
            raise ValueError(msg)
        extra = [phase.name for phase in resolution if phase not in geometry.phases]
        if extra:
            msg = (
                f"Multiscale resolves {', '.join(extra)}, which is not in the geometry"
            )
            raise ValueError(msg)
        for layer in geometry.layers:
            if isinstance(layer, BulkLayer):
                raise _not_built(f"A bulk layer, such as {layer.name!r},")
        ordered = {phase: resolution[phase] for phase in geometry.phases}

        def of(kind):
            return [phase for phase, how in ordered.items() if isinstance(how, kind)]

        media = of(EffectiveMedium)
        if len(media) != 1:
            names = ", ".join(phase.name for phase in media) or "none"
            raise _not_built(f"A stack with other than one effective medium ({names})")
        (pores,) = media
        for layer in geometry.layers:
            if pores not in layer.phases:
                raise _not_built(
                    f"An effective medium, {pores.name!r}, that is not in every "
                    f"layer (it is not in the {layer.name})"
                )
        spheres, shells = {}, {}
        for phase in of(Spheres):
            layers = geometry.layers_of(phase)
            if len(layers) != 1:
                names = ", ".join(layer.name for layer in layers)
                raise _not_built(
                    f"Spheres of {phase.name!r} in several layers ({names})"
                )
            name = layers[0].name
            if name in spheres.values():
                raise _not_built(
                    f"More than one phase of spheres in the {name}, a blend,"
                )
            spheres[phase] = name
        for phase in of(Shells):
            around = [other for other in geometry.neighbours(phase) if other in spheres]
            if len(around) != 1:
                names = ", ".join(other.name for other in around) or "none"
                msg = (
                    f"Shells of {phase.name!r} need to meet one phase of spheres, "
                    f"which they are on; they meet {names}"
                )
                raise ValueError(msg)
            (on,) = around
            if on in shells.values():
                raise _not_built(f"More than one phase of shells on {on.name!r}")
            if set(geometry.neighbours(phase)) != {on, pores}:
                others = ", ".join(
                    other.name
                    for other in geometry.neighbours(phase)
                    if other not in (on, pores)
                )
                msg = (
                    f"Shells of {phase.name!r} on {on.name!r} need to meet "
                    f"{pores.name!r} on their other face, and nothing else"
                    + (f"; they meet {others}" if others else "")
                )
                raise ValueError(msg)
            shells[phase] = on
        for phase in spheres:
            shell = next((s for s, on in shells.items() if on == phase), None)
            meets_pores = bool(geometry.meet(phase, pores))
            if shell is not None and meets_pores:
                raise _not_built(
                    f"Spheres of {phase.name!r} that meet {pores.name!r} both "
                    f"directly and through {shell.name!r}, covered in part,"
                )
            if shell is None and not meets_pores:
                msg = (
                    f"Spheres of {phase.name!r} do not meet {pores.name!r}, nor "
                    "a phase of shells that does"
                )
                raise ValueError(msg)
            expected = {shell or pores}
            others = set(geometry.neighbours(phase)) - expected
            if others:
                names = ", ".join(other.name for other in others)
                raise _not_built(
                    f"An interface of the spheres of {phase.name!r} with {names}"
                )
        return ResolvedStack(
            tuple(layer.name for layer in geometry.layers),
            pores,
            spheres,
            shells,
            self.effective,
            ordered,
        )

    def __str__(self) -> str:
        lines = ["Multiscale"]
        lines += [f"  {phase}: {how}" for phase, how in self.resolution.items()]
        lines.append(f"  effective properties: {self.effective}")
        return "\n".join(lines)


@dataclass(frozen=True)
class SingleParticle:
    """One spherical particle in a reservoir: the smallest representation.

    * The phase ``sphere`` is a sphere, resolved along its radius. Its
      composition is solved for there, and its electric potential is taken as
      uniform over the particle.
    * The phase ``reservoir`` is large and well mixed: it keeps its initial
      composition, and its potential is the reference, zero.
    * Their interface is the surface of the sphere, where the reactions
      between them take place.

    The potential of the particle against the reservoir is given, as a function
    of time, and the current is a result. It is a reduction of a
    :class:`Multiscale` model of one layer, kept as a representation of its
    own for now.

    Parameters
    ----------
    sphere
        The phase that is a sphere.
    reservoir
        The phase around it.
    """

    sphere: Phase
    reservoir: Phase

    def __str__(self) -> str:
        return (
            f"SingleParticle: {self.sphere} is a sphere, in a reservoir of "
            f"{self.reservoir}"
        )

    def __post_init__(self):
        for phase in (self.sphere, self.reservoir):
            if not isinstance(phase, Phase):
                msg = f"SingleParticle needs Phases, not {phase!r}"
                raise TypeError(msg)
        if self.sphere == self.reservoir:
            msg = "SingleParticle needs two different phases"
            raise ValueError(msg)

    def resolve(self, geometry: Stack) -> "SingleParticle":
        """Check that the geometry is the one this is a shape of: one layer
        of the sphere and the reservoir, which meet."""
        if set(geometry.phases) != {self.sphere, self.reservoir} or not geometry.meet(
            self.sphere, self.reservoir
        ):
            names = ", ".join(phase.name for phase in geometry.phases)
            msg = (
                f"SingleParticle needs a geometry of {self.sphere.name!r} and "
                f"{self.reservoir.name!r} alone, which meet; it has {names}"
            )
            raise ValueError(msg)
        return self
