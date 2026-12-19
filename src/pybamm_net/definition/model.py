"""A model as a definition: phases, reactions and their laws."""

from collections.abc import Iterable

from .constitutive import Constitutive, PhaseLaws, Unknowns
from .declarations import Phase
from .laws import Law
from .reactions import Reaction


class Model:
    """The definition of a model: its phases, the reactions between their
    species, and the constitutive laws of both.

    It is checked to be complete when it is made, and it holds no equation:
    those are written when it is built for a representation of its geometry.
    ``print(model)`` shows the laws of every phase and reaction as they were
    resolved, and what is left to solve for.

    Parameters
    ----------
    phases
        The phases.
    reactions
        The reactions. Their species must be in those phases.
    constitutive
        The laws of each phase and the kinetics of each reaction.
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
        self._phase_laws = {
            phase: constitutive.of_phase(phase) for phase in self.phases
        }
        self._kinetics = {
            reaction: constitutive.of_reaction(reaction) for reaction in self.reactions
        }

    def laws(self, phase: Phase) -> PhaseLaws:
        """The laws of a phase, with the defaults taken."""
        return self._phase_laws[phase]

    def kinetics(self, reaction: Reaction) -> Law:
        """The kinetics of a reaction."""
        return self._kinetics[reaction]

    @property
    def unknowns(self) -> dict[Phase, Unknowns]:
        """What is left to solve for in each phase."""
        return {phase: laws.unknowns for phase, laws in self._phase_laws.items()}

    def __str__(self) -> str:
        lines = ["Phases"]
        for laws in self._phase_laws.values():
            lines += ["", str(laws)]
        if self.reactions:
            lines += ["", "Reactions"]
        for reaction, law in self._kinetics.items():
            default = " (default)" if self.constitutive.is_default(reaction) else ""
            lines += ["", str(reaction), f"  kinetics: {law}{default}"]
        return "\n".join(lines)
