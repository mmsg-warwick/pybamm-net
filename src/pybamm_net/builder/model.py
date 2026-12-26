"""A model: a definition built into a PyBaMM model for a representation of its
geometry."""

from collections.abc import Iterable

import pybamm

from ..definition import (
    Constituent,
    Constitutive,
    Definition,
    Phase,
    Reaction,
    ResolvedPhase,
    ResolvedReaction,
    Stack,
    Unknowns,
)
from ..representation import Multiscale, SingleParticle
from .porous_stack import build_porous_stack
from .single_particle import build_single_particle

#: What writes the equations of a model, for each representation.
BUILDERS = {SingleParticle: build_single_particle, Multiscale: build_porous_stack}


class Model(pybamm.lithium_ion.BaseModel):
    """A model, made from what is in it, its laws and a representation of its
    geometry. It is a PyBaMM model, ready to be solved::

        model = net.Model(
            geometry=..., reactions=..., constitutive=..., representation=...
        )
        pybamm.Simulation(model, parameter_values=...).solve(...)

    Its equations, initial conditions, events and output variables are derived
    when it is made, and its parameters are named and described.
    ``print(model)`` shows the laws of every phase and reaction as they were
    resolved, what they leave to solve for, and the representation.

    Parameters
    ----------
    geometry
        The layers and the phases in each, a :class:`~pybamm_net.Stack`. The
        phases of the model are those of its geometry.
    reactions
        The reactions. Their species must be in those phases, and the phases
        of a reaction must have an interface.
    constitutive
        The laws of each phase and of each reaction.
    representation
        How the phases are resolved, such as :class:`~pybamm_net.Multiscale`,
        which says on which scale each species moves, or
        :class:`~pybamm_net.SingleParticle`.
    terminals
        Two charged species, each of a phase, through which the outside is
        connected to the model, such as ``(graphite[e], nmc[e])``: the
        potential of the first is the reference, the voltage is that of the
        second against the first, and a positive current leaves through the
        second. With terminals the model is driven by "Current function [A]"
        or by a ``pybamm.Experiment``.
    solve_for
        Reserved for the choice of the variables that are solved for, which is
        a matter of numerics and does not change the model. Each occupancy is
        the one its free energy of mixing is written in.
    name
        Name of the PyBaMM model; one is made from the phases if not given.
    default_parameter_values
        The parameter values that a simulation takes if it is given none.

    Attributes
    ----------
    definition
        The :class:`~pybamm_net.Definition` of the model: its phases,
        reactions and laws, without the representation and without PyBaMM.
    representation
        The representation of its geometry.
    shape
        The representation applied to the geometry: the role of every phase,
        such as which phase of spheres a shell is on.
    placements
        Where each reaction takes place, in words: the interface of its
        phases, as the representation resolves it.
    parameter_descriptions
        What each of its parameters is, under its name. A parameter of a
        reaction says which equation it is for: its value depends on the
        direction in which the reaction is written.
    """

    def __init__(
        self,
        geometry: Stack,
        reactions: Iterable[Reaction],
        constitutive: Constitutive,
        representation,
        terminals: tuple[Constituent, Constituent] | None = None,
        solve_for=None,
        name: str | None = None,
        default_parameter_values: pybamm.ParameterValues | None = None,
    ):
        definition = Definition(geometry, reactions, constitutive, terminals)
        self._build(
            definition, representation, solve_for, name, default_parameter_values
        )

    @classmethod
    def from_definition(
        cls,
        definition: Definition,
        representation,
        solve_for=None,
        name=None,
        default_parameter_values=None,
    ) -> "Model":
        """The model of a definition that already exists, for a representation
        of its geometry."""
        model = cls.__new__(cls)
        model._build(
            definition, representation, solve_for, name, default_parameter_values
        )
        return model

    def _build(self, definition, representation, solve_for, name, default_values):
        if not isinstance(definition, Definition):
            msg = f"A model is built from a Definition, not from {definition!r}"
            raise TypeError(msg)
        if solve_for is not None:
            msg = (
                "solve_for is reserved for the choice of the variables that are "
                "solved for, and is not implemented: each occupancy is the one its "
                "free energy of mixing is written in"
            )
            raise NotImplementedError(msg)
        if type(representation) not in BUILDERS:
            msg = f"Cannot build a model for the representation {representation!r}"
            raise TypeError(msg)
        # PyBaMM's experiments drive a battery model through its circuit, and
        # the lithium-ion base model is the one that has it. Nothing here is
        # specific to lithium.
        super().__init__(name=name or "model")
        # PyBaMM's electrode state-of-health solver reads open-circuit
        # potentials under the names of its own models
        self.calc_esoh = False
        self.definition = definition
        self.representation = representation
        self.shape = representation
        self.parameter_descriptions: dict[str, str] = {}
        self.placements: dict[Reaction, str] = {}
        self._default_parameter_values = default_values
        self._geometry: dict = {}
        self._var_pts: dict = {}
        BUILDERS[type(representation)](self)
        if name is None:
            self.name = self._default_name

    # The definition ---------------------------------------------------------------

    @property
    def phases(self) -> tuple[Phase, ...]:
        """The phases of the model."""
        return self.definition.phases

    @property
    def reactions(self) -> tuple[Reaction, ...]:
        """The reactions of the model."""
        return self.definition.reactions

    def laws(self, declared: Phase | Reaction) -> ResolvedPhase | ResolvedReaction:
        """The laws of a phase or of a reaction, with the defaults taken."""
        return self.definition.laws(declared)

    @property
    def unknowns(self) -> dict[Phase, Unknowns]:
        """What is left to solve for in each phase, once its laws are known."""
        return self.definition.unknowns

    def __str__(self) -> str:
        text = f"{self.definition}\n\nRepresentation\n\n{self.shape}"
        if self.placements:
            placed = "\n".join(
                f"{reaction.name}: {where}"
                for reaction, where in self.placements.items()
            )
            text += f"\n\nWhere the reactions take place\n\n{placed}"
        return text

    # The parameters ---------------------------------------------------------------

    def describe_parameters(self) -> str:
        """The parameters of the model, each with what it is."""
        return "\n".join(
            f"{name}\n    {description}"
            for name, description in self.parameter_descriptions.items()
        )

    # What PyBaMM needs to solve it ------------------------------------------------

    @property
    def default_parameter_values(self):
        """The parameter values that a simulation takes if it is given none:
        those that the model was made with, and otherwise none, so that
        PyBaMM names the first parameter that has no value."""
        if self._default_parameter_values is None:
            return pybamm.ParameterValues({})
        return self._default_parameter_values.copy()

    @property
    def default_geometry(self):
        return pybamm.Geometry(self._geometry)

    @property
    def default_var_pts(self):
        return dict(self._var_pts)

    @property
    def default_submesh_types(self):
        return dict.fromkeys(self._geometry, pybamm.Uniform1DSubMesh)

    @property
    def default_spatial_methods(self):
        return {name: pybamm.FiniteVolume() for name in self._geometry}

    @property
    def default_solver(self):
        return pybamm.IDAKLUSolver()
