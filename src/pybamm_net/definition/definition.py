"""The definition of a model: geometry, phases, reactions and their laws."""

from collections.abc import Iterable
from itertools import combinations

from .constitutive import Constitutive, ResolvedPhase, ResolvedReaction, Unknowns
from .declarations import Constituent, Phase
from .layers import Interface, Stack
from .reactions import Reaction


class Definition:
    """The definition of a model: its layers and the phases in them, the
    reactions between their species, and the constitutive laws of phases and
    reactions. It is the formulation of the model, and knows nothing of the
    scales on which it is resolved or of what solves it.

    It is checked to be complete when it is made, with an error that lists
    everything that is missing. ``print(definition)`` shows the geometry, the
    interfaces with the reactions on each, and the laws of every phase and
    reaction as they were resolved, with what is left to solve for.

    A :class:`~pybamm_net.Model` makes its own from the same arguments, so a
    definition is made directly only to be looked at without a representation,
    or to be used for several.

    Parameters
    ----------
    geometry
        The layers and the phases in them, a :class:`Stack`. The phases of
        the model are those of its geometry.
    reactions
        The reactions. Their species must be in those phases, and a reaction
        between two phases needs an interface between them: that is where it
        takes place.
    constitutive
        The laws of each phase and of each reaction.
    terminals
        Two charged species, each of a phase, that the outside can take from
        the model and give to it: the electrons of the two electrodes of a
        cell. The potential of the phase of the first is the reference, zero.
        The voltage is that of the second against the first, and a positive
        current leaves the model through the second. A model with nothing
        connected to it has none.
    """

    def __init__(
        self,
        geometry: Stack,
        reactions: Iterable[Reaction],
        constitutive: Constitutive,
        terminals: tuple[Constituent, Constituent] | None = None,
    ):
        if not isinstance(geometry, Stack):
            msg = (
                "The geometry of a model is a Stack of layers, such as "
                f"Stack(PorousLayer(name, [phases])); got {geometry!r}"
            )
            raise TypeError(msg)
        self.geometry = geometry
        self.phases = geometry.phases
        self.reactions = tuple(reactions)
        for reaction in self.reactions:
            if not isinstance(reaction, Reaction):
                name = getattr(reaction, "name", None)
                got = (
                    f"the {type(reaction).__name__} {name!r}"
                    if isinstance(name, str)
                    else repr(reaction)
                )
                msg = (
                    "The reactions of a model are Reactions, such as "
                    f"net.Reaction(name, equation); got {got}"
                )
                raise TypeError(msg)
        self.constitutive = constitutive
        names = [reaction.name for reaction in self.reactions]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            msg = f"The model has more than one reaction called {twice[0]!r}"
            raise ValueError(msg)
        for reaction in self.reactions:
            for phase in reaction.phases:
                if phase not in self.phases:
                    msg = (
                        f"Reaction {reaction.name!r} has species of phase "
                        f"{phase.name!r}, which is not a phase of the geometry"
                    )
                    raise ValueError(msg)
            pairs = list(combinations(reaction.phases, 2))
            apart = [pair for pair in pairs if not geometry.meet(*pair)]
            if apart:
                first, second = apart[0]
                msg = (
                    f"Reaction {reaction.name!r} is between {first.name!r} and "
                    f"{second.name!r}, which have no interface: they must be "
                    "phases of one layer, with that pair among its interfaces"
                )
                raise ValueError(msg)
        for key in constitutive:
            if key not in self.phases and key not in self.reactions:
                kind = "phase" if isinstance(key, Phase) else "reaction"
                msg = (
                    f"Laws are given for {kind} {key.name!r}, which is not in the model"
                )
                raise ValueError(msg)
        constitutive.check_complete((*self.phases, *self.reactions))
        self._phases = {phase: constitutive.of_phase(phase) for phase in self.phases}
        self._reactions = {
            reaction: constitutive.of_reaction(reaction) for reaction in self.reactions
        }
        self.terminals = self._checked_terminals(terminals)

    def _checked_terminals(self, terminals):
        if terminals is None:
            return None
        terminals = tuple(terminals)
        if len(terminals) != 2 or not all(
            isinstance(terminal, Constituent) for terminal in terminals
        ):
            msg = (
                "terminals are two species, each of a phase, such as "
                f"(graphite[e], nmc[e]); got {terminals!r}"
            )
            raise TypeError(msg)
        for terminal in terminals:
            if terminal.phase not in self.phases:
                msg = (
                    f"Terminal {terminal} is of phase {terminal.phase.name!r}, "
                    "which is not a phase of the model"
                )
                raise ValueError(msg)
            if terminal.species.charge == 0:
                msg = f"Terminal {terminal} carries no charge, so no current"
                raise ValueError(msg)
        if terminals[0].phase == terminals[1].phase:
            msg = (
                f"The two terminals are of the same phase, {terminals[0].phase.name!r}"
            )
            raise ValueError(msg)
        return terminals

    def laws(self, declared: Phase | Reaction) -> ResolvedPhase | ResolvedReaction:
        """The laws of a phase or of a reaction, with the defaults taken."""
        resolved = self._phases if isinstance(declared, Phase) else self._reactions
        return resolved[declared]

    @property
    def unknowns(self) -> dict[Phase, Unknowns]:
        """What is left to solve for in each phase."""
        return {phase: laws.unknowns for phase, laws in self._phases.items()}

    def interfaces(self, reaction: Reaction) -> tuple[Interface, ...]:
        """The interfaces on which a reaction takes place: those of the two
        phases it is between, and none for a reaction within one phase."""
        if len(reaction.phases) != 2:
            return ()
        return self.geometry.meet(*reaction.phases)

    def on(self, interface: Interface) -> tuple[Reaction, ...]:
        """The reactions that take place on an interface."""
        return tuple(
            reaction
            for reaction in self.reactions
            if interface in self.interfaces(reaction)
        )

    def __str__(self) -> str:
        lines = ["Geometry", "", *(str(layer) for layer in self.geometry.layers)]
        if self.geometry.interfaces:
            lines += ["", "Interfaces", ""]
        for interface in self.geometry.interfaces:
            names = ", ".join(reaction.name for reaction in self.on(interface))
            lines += [str(interface), f"    {names or 'no reaction'}"]
        lines += ["", "Phases"]
        for laws in self._phases.values():
            lines += ["", str(laws)]
        if self.reactions:
            lines += ["", "Reactions"]
        for laws in self._reactions.values():
            lines += ["", str(laws)]
        if self.terminals is not None:
            first, second = self.terminals
            lines += [
                "",
                "Terminals",
                "",
                f"{first}: the reference of the potential",
                f"{second}: a positive current leaves through it",
            ]
        return "\n".join(lines)
