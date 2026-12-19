"""The constitutive specification of a model: its laws, per phase and reaction."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .declarations import Phase, Species
from .laws import PHASE_SLOTS, REACTION_SLOTS, REPEATABLE_SLOTS, Law, Mixing
from .reactions import Reaction


@dataclass(frozen=True)
class Unknowns:
    """What is left to solve for in a phase, once its laws are known.

    A phase has as many compositions as species. Each constraint among its
    laws fixes one of them in terms of the others, and brings in a multiplier.

    Attributes
    ----------
    compositions
        The species whose occupancies are unknowns.
    multipliers
        The multipliers that are solved for, such as the potential.
    not_solved
        The multipliers that no model solves for at present, such as the
        pressure.
    """

    compositions: tuple[Species, ...]
    multipliers: tuple[str, ...]
    not_solved: tuple[str, ...]

    def __str__(self) -> str:
        parts = [f"occupancy of {species}" for species in self.compositions]
        parts += list(self.multipliers)
        return ", ".join(parts)


@dataclass(frozen=True)
class PhaseLaws:
    """The laws of one phase, with every slot filled.

    Attributes
    ----------
    phase
        The phase.
    laws
        Its laws, in the order of the slots.
    from_defaults
        Those of them that the phase did not state, and took from the defaults.
    """

    phase: Phase
    laws: tuple[Law, ...]
    from_defaults: tuple[Law, ...] = ()

    def slot(self, name: str) -> tuple[Law, ...]:
        """The laws in a slot."""
        return tuple(law for law in self.laws if law.slot == name)

    @property
    def mixing(self) -> Mixing:
        """The free energy of mixing of the phase."""
        return self.slot("mixing")[0]

    @property
    def constraints(self) -> tuple[Law, ...]:
        """The laws that fix a composition in terms of the others."""
        return tuple(law for law in self.laws if law.multiplier is not None)

    @property
    def unknowns(self) -> Unknowns:
        """What is left to solve for in the phase."""
        constraints = self.constraints
        return Unknowns(
            compositions=self.mixing.compositions,
            multipliers=tuple(
                law.multiplier for law in constraints if law.multiplier_solved
            ),
            not_solved=tuple(
                law.multiplier for law in constraints if not law.multiplier_solved
            ),
        )

    def __str__(self) -> str:
        lines = [f"{self.phase} ({', '.join(str(s) for s in self.phase.species)})"]
        for name in PHASE_SLOTS:
            laws = ", ".join(
                f"{law} (default)" if law in self.from_defaults else str(law)
                for law in self.slot(name)
            )
            lines.append(f"  {name}: {laws}")
        unknowns = self.unknowns
        lines.append(f"  unknowns: {unknowns}")
        if unknowns.not_solved:
            lines.append(f"  not solved for: {', '.join(unknowns.not_solved)}")
        return "\n".join(lines)


def _as_laws(key, laws) -> tuple[Law, ...]:
    laws = (laws,) if isinstance(laws, Law) else tuple(laws)
    for law in laws:
        if not isinstance(law, Law):
            msg = f"The laws of {key.name!r} must be laws, not {law!r}"
            raise TypeError(msg)
    return laws


def _check_slots(owner: str, laws: Iterable[Law], slots: tuple[str, ...]) -> None:
    """No law in a slot that is not one of ``slots``, and no slot filled twice
    unless it can be."""
    filled: dict[str, Law] = {}
    for law in laws:
        if law.slot not in slots:
            msg = (
                f"{law} is a law of {law.slot}, which {owner} has no slot for: "
                f"it takes {', '.join(slots)}"
            )
            raise ValueError(msg)
        if law.slot in filled and law.slot not in REPEATABLE_SLOTS:
            msg = (
                f"{owner} is given two laws of {law.slot}: {filled[law.slot]} and {law}"
            )
            raise ValueError(msg)
        filled[law.slot] = law


class Constitutive:
    """Everything arguable about a model: the laws of each phase and the
    kinetics of each reaction.

    The laws of a phase fill four slots: its free energy of mixing, its
    mechanics, its charge and its transport. Each is filled exactly once,
    except transport, which may have a law for each of several species. A
    reaction has one slot, its kinetics.

    Parameters
    ----------
    laws
        The laws, under the phase or the reaction they are for: a list of laws
        for a phase, one law for a reaction.
    defaults
        Laws for the slots that a phase or a reaction leaves empty. This is
        shorthand: a default is taken only where nothing is stated, a stated
        law is never replaced, and a slot that neither fills is an error. A
        default cannot name species, so it is a law such as
        :class:`~pybamm_net.definition.laws.Incompressible`.
    """

    def __init__(
        self,
        laws: Mapping[Phase | Reaction, Law | Iterable[Law]],
        defaults: Iterable[Law] = (),
    ):
        self._laws: dict[Phase | Reaction, tuple[Law, ...]] = {}
        for key, given in laws.items():
            if not isinstance(key, Phase | Reaction):
                msg = f"Laws are given for a Phase or a Reaction, not for {key!r}"
                raise TypeError(msg)
            stated = _as_laws(key, given)
            if isinstance(key, Phase):
                self._check_phase(key, stated)
            else:
                _check_slots(f"reaction {key.name!r}", stated, REACTION_SLOTS)
            self._laws[key] = stated

        self.defaults = tuple(defaults)
        for law in self.defaults:
            if not isinstance(law, Law):
                msg = f"A default must be a law, not {law!r}"
                raise TypeError(msg)
            if law.species:
                msg = (
                    f"{law} cannot be a default, because it names species: "
                    "give it to its phase"
                )
                raise ValueError(msg)
        _check_slots("the defaults", self.defaults, PHASE_SLOTS + REACTION_SLOTS)

    @staticmethod
    def _check_phase(phase: Phase, laws: tuple[Law, ...]) -> None:
        owner = f"phase {phase.name!r}"
        _check_slots(owner, laws, PHASE_SLOTS)
        moved: dict[Species, Law] = {}
        for law in laws:
            for species in law.species:
                if species not in phase:
                    msg = (
                        f"{law} names {species.name!r}, which is not a species "
                        f"of {owner}"
                    )
                    raise ValueError(msg)
            if law.slot == "transport":
                for species in law.moves:
                    if species in moved:
                        msg = (
                            f"{owner} is given two transport laws for "
                            f"{species.name!r}: {moved[species]} and {law}"
                        )
                        raise ValueError(msg)
                    moved[species] = law

    def _resolve(self, key, slots) -> tuple[tuple[Law, ...], tuple[Law, ...]]:
        """The laws of a phase or a reaction with the defaults taken, in the
        order of the slots, and those that are defaults."""
        stated = self._laws.get(key, ())
        filled = {law.slot for law in stated}
        taken = tuple(
            law for law in self.defaults if law.slot in slots and law.slot not in filled
        )
        laws = tuple(
            law for slot in slots for law in (*stated, *taken) if law.slot == slot
        )
        kind = "Phase" if isinstance(key, Phase) else "Reaction"
        empty = [slot for slot in slots if slot not in {law.slot for law in laws}]
        if empty:
            msg = (
                f"{kind} {key.name!r} has no law of {', '.join(empty)}: state "
                "one for it, or give a default"
            )
            raise ValueError(msg)
        return laws, taken

    def of_phase(self, phase: Phase) -> PhaseLaws:
        """The laws of a phase, with the defaults taken where it states
        nothing. Raises if a slot is left empty, if a law lacks one that it
        requires, or if the laws do not leave the unknowns that the free
        energy of mixing is a function of."""
        laws, taken = self._resolve(phase, PHASE_SLOTS)
        resolved = PhaseLaws(phase, laws, taken)
        for law in laws:
            for required in law.requires:
                if not any(isinstance(other, required) for other in laws):
                    msg = (
                        f"{law} of phase {phase.name!r} holds for a phase that is "
                        f"{required.__name__}, which this one is not"
                    )
                    raise ValueError(msg)
        free = len(phase.species) - len(resolved.constraints)
        described = len(resolved.mixing.compositions)
        if free != described:
            msg = (
                f"Phase {phase.name!r} has {len(phase.species)} species and "
                f"{len(resolved.constraints)} constraints, which leave {free} "
                f"compositions to solve for, but {resolved.mixing} is a function "
                f"of {described}"
            )
            raise ValueError(msg)
        return resolved

    def of_reaction(self, reaction: Reaction) -> Law:
        """The kinetics of a reaction, the default if it states none."""
        laws, _ = self._resolve(reaction, REACTION_SLOTS)
        return laws[0]

    def is_default(self, reaction: Reaction) -> bool:
        """Whether the kinetics of a reaction are the default."""
        return bool(self._resolve(reaction, REACTION_SLOTS)[1])

    def __contains__(self, key) -> bool:
        return key in self._laws

    def __iter__(self):
        return iter(self._laws)
