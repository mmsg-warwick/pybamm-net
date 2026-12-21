"""The definition of a model: phases, reactions and their laws."""

from collections.abc import Iterable

from .constitutive import Constitutive, ResolvedPhase, ResolvedReaction, Unknowns
from .declarations import Phase
from .reactions import Reaction


class Definition:
    """The definition of a model: its phases, the reactions between their
    species, and the constitutive laws of both. It is the formulation of the
    model, and knows nothing of how the geometry is represented or of what
    solves it.

    It is checked to be complete when it is made, with an error that lists
    everything that is missing. ``print(definition)`` shows the laws of every
    phase and reaction as they were resolved, and what is left to solve for.

    A :class:`~pybamm_net.Model` makes its own from the same arguments, so a
    definition is made directly only to be looked at without a representation,
    or to be used for several.

    Parameters
    ----------
    phases
        The phases.
    reactions
        The reactions. Their species must be in those phases.
    constitutive
        The laws of each phase and of each reaction.
    """

    def __init__(
        self,
        phases: Iterable[Phase],
        reactions: Iterable[Reaction],
        constitutive: Constitutive,
    ):
        self.phases = tuple(phases)
        self.reactions = tuple(reactions)
        self.constitutive = constitutive
        for kind, declared in (("phase", self.phases), ("reaction", self.reactions)):
            names = [item.name for item in declared]
            twice = sorted({name for name in names if names.count(name) > 1})
            if twice:
                msg = f"The model has more than one {kind} called {twice[0]!r}"
                raise ValueError(msg)
        regions = [phase.region for phase in self.phases]
        for region in regions:
            if regions.count(region) > 1:
                msg = f"The model has more than one phase in region {region.name!r}"
                raise ValueError(msg)
        for reaction in self.reactions:
            for phase in reaction.phases:
                if phase not in self.phases:
                    msg = (
                        f"Reaction {reaction.name!r} has species of phase "
                        f"{phase.name!r}, which is not a phase of the model"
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

    def laws(self, declared: Phase | Reaction) -> ResolvedPhase | ResolvedReaction:
        """The laws of a phase or of a reaction, with the defaults taken."""
        resolved = self._phases if isinstance(declared, Phase) else self._reactions
        return resolved[declared]

    @property
    def unknowns(self) -> dict[Phase, Unknowns]:
        """What is left to solve for in each phase."""
        return {phase: laws.unknowns for phase, laws in self._phases.items()}

    def __str__(self) -> str:
        lines = ["Phases"]
        for laws in self._phases.values():
            lines += ["", str(laws)]
        if self.reactions:
            lines += ["", "Reactions"]
        for laws in self._reactions.values():
            lines += ["", str(laws)]
        return "\n".join(lines)
