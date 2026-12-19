"""The constitutive specification of a model: its laws, per phase and reaction."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields

from .declarations import Phase, Species
from .laws import (
    Charge,
    Constraint,
    Kinetics,
    Law,
    Mechanics,
    Mixing,
    Transport,
    Volume,
)
from .reactions import Reaction


def _check_law(owner: str, slot: str, law, kind: type[Law]) -> None:
    if law is not None and not isinstance(law, kind):
        msg = f"{owner}: {slot}= takes a law of {slot}, not {law!r}"
        raise TypeError(msg)


@dataclass(frozen=True)
class PhaseLaws:
    """The laws of a phase, by slot. Each slot is filled once; a slot left out
    is taken from the defaults of the :class:`Constitutive` it is given to.

    Parameters
    ----------
    mixing
        The free energy of mixing: the part of the free energy of the phase
        that depends on its composition.
    mechanics
        How the phase answers to pressure.
    charge
        How the charges of its species are arranged.
    transport
        The fluxes of its species: one law, or a list of them that between
        them account for every species of the phase, each once.
    """

    mixing: Mixing | None = None
    mechanics: Mechanics | None = None
    charge: Charge | None = None
    transport: tuple[Transport, ...] = ()

    def __post_init__(self):
        transport = self.transport
        transport = (transport,) if isinstance(transport, Law) else tuple(transport)
        object.__setattr__(self, "transport", transport)
        _check_law("PhaseLaws", "mixing", self.mixing, Mixing)
        _check_law("PhaseLaws", "mechanics", self.mechanics, Mechanics)
        _check_law("PhaseLaws", "charge", self.charge, Charge)
        accounted: dict[Species, Law] = {}
        for law in transport:
            _check_law("PhaseLaws", "transport", law, Transport)
            for species in law.species:
                if species in accounted:
                    msg = (
                        f"Two transport laws account for {species.name!r}: "
                        f"{accounted[species]} and {law}"
                    )
                    raise ValueError(msg)
                accounted[species] = law

    @property
    def laws(self) -> tuple[Law, ...]:
        """The laws that are stated, in the order of the slots."""
        single = (self.mixing, self.mechanics, self.charge)
        return (*(law for law in single if law is not None), *self.transport)


@dataclass(frozen=True)
class ReactionLaws:
    """The laws of a reaction, by slot. A slot left out is taken from the
    defaults of the :class:`Constitutive` it is given to.

    Parameters
    ----------
    kinetics
        The rate of the reaction, given its driving force.
    volume
        What the reaction does to the volume of the phases it is between.
    """

    kinetics: Kinetics | None = None
    volume: Volume | None = None

    def __post_init__(self):
        _check_law("ReactionLaws", "kinetics", self.kinetics, Kinetics)
        _check_law("ReactionLaws", "volume", self.volume, Volume)

    @property
    def laws(self) -> tuple[Law, ...]:
        """The laws that are stated, in the order of the slots."""
        return tuple(law for law in (self.kinetics, self.volume) if law is not None)


@dataclass(frozen=True)
class Defaults:
    """Laws for the slots that a phase or a reaction leaves out.

    This is shorthand for stating the law in each of them: a default is taken
    only where nothing is stated, a stated law is never replaced, and a slot
    that neither fills is an error. Only the slots whose laws name no species
    can have a default.

    Parameters
    ----------
    mechanics, charge
        For the phases.
    kinetics, volume
        For the reactions.
    """

    mechanics: Mechanics | None = None
    charge: Charge | None = None
    kinetics: Kinetics | None = None
    volume: Volume | None = None

    def __post_init__(self):
        _check_law("Defaults", "mechanics", self.mechanics, Mechanics)
        _check_law("Defaults", "charge", self.charge, Charge)
        _check_law("Defaults", "kinetics", self.kinetics, Kinetics)
        _check_law("Defaults", "volume", self.volume, Volume)


@dataclass(frozen=True)
class Unknowns:
    """What is left to solve for in a phase, once its laws are known.

    A phase has as many compositions as species. Each constraint among its
    laws fixes one of them in terms of the others, and brings in a multiplier.

    Attributes
    ----------
    compositions
        The species whose occupancies are unknowns: those that the free energy
        of mixing is a function of.
    multipliers
        The multipliers that are solved for, such as the potential.
    not_solved
        The multipliers that no model solves for at present, such as the
        pressure.
    fixed
        The species whose compositions the constraints fix, each with the
        constraint that fixes it.
    """

    compositions: tuple[Species, ...]
    multipliers: tuple[str, ...]
    not_solved: tuple[str, ...]
    fixed: tuple[tuple[Species, Constraint], ...]

    def __str__(self) -> str:
        parts = [f"occupancy of {species}" for species in self.compositions]
        parts += list(self.multipliers)
        return ", ".join(parts)


@dataclass(frozen=True)
class ResolvedPhase:
    """A phase with every slot of its laws filled.

    Attributes
    ----------
    phase
        The phase.
    laws
        Its laws, with the defaults taken.
    from_defaults
        The slots that the phase left out, and took from the defaults.
    unknowns
        What is left to solve for.
    """

    phase: Phase
    laws: PhaseLaws
    from_defaults: tuple[str, ...]
    unknowns: Unknowns

    def __str__(self) -> str:
        lines = [f"{self.phase} ({', '.join(str(s) for s in self.phase.species)})"]
        for field in fields(self.laws):
            laws = getattr(self.laws, field.name)
            laws = laws if isinstance(laws, tuple) else (laws,)
            default = " (default)" if field.name in self.from_defaults else ""
            stated = ", ".join(str(law) for law in laws)
            lines.append(f"  {field.name}: {stated}{default}")
        lines.append(f"  unknowns: {self.unknowns}")
        fixed = ", ".join(
            f"{species} {law.fixes} ({law})" for species, law in self.unknowns.fixed
        )
        lines.append(f"  fixed: {fixed}")
        if self.unknowns.not_solved:
            lines.append(f"  not solved for: {', '.join(self.unknowns.not_solved)}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ResolvedReaction:
    """A reaction with every slot of its laws filled; see
    :class:`ResolvedPhase`."""

    reaction: Reaction
    laws: ReactionLaws
    from_defaults: tuple[str, ...]

    def __str__(self) -> str:
        lines = [str(self.reaction)]
        for field in fields(self.laws):
            default = " (default)" if field.name in self.from_defaults else ""
            lines.append(f"  {field.name}: {getattr(self.laws, field.name)}{default}")
        return "\n".join(lines)


class IncompleteModelError(ValueError):
    """Laws are missing: a slot is empty, or a species has no transport law.
    The message lists everything that is missing."""


def _incomplete(gaps: Mapping[str, list[str]]) -> IncompleteModelError:
    width = max(len(name) for name in gaps) + 1
    lines = [
        f"  {name + ':':<{width}} {'; '.join(found)}" for name, found in gaps.items()
    ]
    return IncompleteModelError(
        "Laws are missing. State them, or give a default where one can be given.\n"
        + "\n".join(lines)
    )


class Constitutive:
    """Everything arguable about a model: the laws of each phase and of each
    reaction.

    Parameters
    ----------
    laws
        :class:`PhaseLaws` under each phase and :class:`ReactionLaws` under
        each reaction. A phase or a reaction that is left out takes all its
        laws from the defaults.
    defaults
        Laws for the slots left out; see :class:`Defaults`.
    """

    def __init__(
        self,
        laws: Mapping[Phase | Reaction, PhaseLaws | ReactionLaws],
        defaults: Defaults | None = None,
    ):
        self.defaults = Defaults() if defaults is None else defaults
        if not isinstance(self.defaults, Defaults):
            msg = f"defaults= takes Defaults, not {defaults!r}"
            raise TypeError(msg)
        self._laws: dict[Phase | Reaction, PhaseLaws | ReactionLaws] = {}
        for key, stated in laws.items():
            if isinstance(key, Phase):
                kind, expected = "phase", PhaseLaws
            elif isinstance(key, Reaction):
                kind, expected = "reaction", ReactionLaws
            else:
                msg = f"Laws are given for a Phase or a Reaction, not for {key!r}"
                raise TypeError(msg)
            if not isinstance(stated, expected):
                msg = (
                    f"The laws of {kind} {key.name!r} are given as "
                    f"{expected.__name__}, not {stated!r}"
                )
                raise TypeError(msg)
            if isinstance(key, Phase):
                for law in stated.laws:
                    for species in law.species:
                        if species not in key:
                            msg = (
                                f"{law} names {species.name!r}, which is not a "
                                f"species of phase {key.name!r}"
                            )
                            raise ValueError(msg)
            self._laws[key] = stated

    def _filled(self, key, empty):
        """The laws of a phase or a reaction with the defaults taken, and the
        slots that were."""
        stated = self._laws.get(key, empty)
        values, taken = {}, []
        for field in fields(stated):
            value = getattr(stated, field.name)
            default = getattr(self.defaults, field.name, None)
            if value is None and default is not None:
                value = default
                taken.append(field.name)
            values[field.name] = value
        return type(stated)(**values), tuple(taken)

    def gaps(self, key: Phase | Reaction) -> list[str]:
        """What is missing from the laws of a phase or a reaction: its empty
        slots, and for a phase the species that no transport law accounts
        for."""
        is_phase = isinstance(key, Phase)
        laws, _ = self._filled(key, PhaseLaws() if is_phase else ReactionLaws())
        found = [
            f"no law of {field.name}"
            for field in fields(laws)
            if getattr(laws, field.name) in (None, ())
        ]
        if is_phase and laws.transport:
            accounted = {s for law in laws.transport for s in law.species}
            found += [
                f"{species} has no transport law"
                for species in key.species
                if species not in accounted
            ]
        return found

    def of_phase(self, phase: Phase) -> ResolvedPhase:
        """The laws of a phase, with the defaults taken where it states
        nothing, and what they leave to solve for.

        Raises :class:`IncompleteModelError` if anything is missing, and
        ``ValueError`` if a law lacks one that it requires or if the laws do
        not leave the unknowns that the free energy of mixing is a function
        of."""
        gaps = self.gaps(phase)
        if gaps:
            raise _incomplete({phase.name: gaps})
        laws, taken = self._filled(phase, PhaseLaws())
        for law in laws.laws:
            for required in law.requires:
                if not any(isinstance(other, required) for other in laws.laws):
                    msg = (
                        f"{law} of phase {phase.name!r} holds for a phase that is "
                        f"{required.__name__}, which this one is not"
                    )
                    raise ValueError(msg)
        return ResolvedPhase(phase, laws, taken, self._unknowns(phase, laws))

    @staticmethod
    def _unknowns(phase: Phase, laws: PhaseLaws) -> Unknowns:
        constraints = [law for law in laws.laws if isinstance(law, Constraint)]
        compositions = laws.mixing.compositions
        free = len(phase.species) - len(constraints)
        if free != len(compositions):
            msg = (
                f"Phase {phase.name!r} has {len(phase.species)} species and "
                f"{len(constraints)} constraints, which leave {free} "
                f"compositions to solve for, but {laws.mixing} is a function "
                f"of {len(compositions)}"
            )
            raise ValueError(msg)
        # Incompressibility fixes the species that fills the rest, and
        # electroneutrality the one that is then left.
        fixed = [(laws.mixing.filler, laws.mechanics)]
        left = [
            species
            for species in phase.species
            if species not in compositions and species != laws.mixing.filler
        ]
        for species in left:
            if species.charge == 0:
                msg = (
                    f"{laws.charge} of phase {phase.name!r} would have to fix "
                    f"the composition of {species.name!r}, which has no charge"
                )
                raise ValueError(msg)
            if not any(other.charge * species.charge < 0 for other in phase.species):
                msg = (
                    f"{laws.charge} of phase {phase.name!r} fixes the composition "
                    f"of {species.name!r}, but no species of the phase has a "
                    "charge of the other sign for it to balance"
                )
                raise ValueError(msg)
            fixed.append((species, laws.charge))
        return Unknowns(
            compositions=compositions,
            multipliers=tuple(c.multiplier for c in constraints if c.multiplier_solved),
            not_solved=tuple(
                c.multiplier for c in constraints if not c.multiplier_solved
            ),
            fixed=tuple(fixed),
        )

    def of_reaction(self, reaction: Reaction) -> ResolvedReaction:
        """The laws of a reaction, with the defaults taken where it states
        nothing. Raises :class:`IncompleteModelError` if a slot is empty."""
        gaps = self.gaps(reaction)
        if gaps:
            raise _incomplete({reaction.name: gaps})
        laws, taken = self._filled(reaction, ReactionLaws())
        return ResolvedReaction(reaction, laws, taken)

    def check_complete(self, declared: Iterable[Phase | Reaction]) -> None:
        """Raise :class:`IncompleteModelError`, listing everything that is
        missing from the laws of these phases and reactions, if anything
        is."""
        gaps = {item.name: self.gaps(item) for item in declared}
        gaps = {name: found for name, found in gaps.items() if found}
        if gaps:
            raise _incomplete(gaps)

    def __contains__(self, key) -> bool:
        return key in self._laws

    def __iter__(self):
        return iter(self._laws)
