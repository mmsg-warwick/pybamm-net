"""The PyBaMM model that a definition is built into."""

import pybamm


class BuiltModel(pybamm.BaseModel):
    """A PyBaMM model built from a definition. It is solved as any PyBaMM
    model, with ``pybamm.Simulation(model, parameter_values=...)``.

    Attributes
    ----------
    definition
        The :class:`~pybamm_net.Model` it was built from.
    representation
        The representation of the geometry it was built for.
    parameter_descriptions
        What each of its parameters is, under its name. A parameter of a
        reaction says which equation it is for: its value depends on the
        direction in which the reaction is written.
    """

    def __init__(self, name, definition, representation):
        super().__init__(name)
        self.definition = definition
        self.representation = representation
        self.parameter_descriptions: dict[str, str] = {}
        self._geometry: dict = {}
        self._var_pts: dict = {}

    def describe_parameters(self) -> str:
        """The parameters of the model, each with what it is."""
        return "\n".join(
            f"{name}\n    {description}"
            for name, description in self.parameter_descriptions.items()
        )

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
