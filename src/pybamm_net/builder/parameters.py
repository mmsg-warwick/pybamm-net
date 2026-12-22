"""The parameters of a built model: their names, and what each one is.

Names are generated from the names that a definition gives to its phases,
reactions and regions. They follow PyBaMM's wording, so that a phase called
"negative electrode" gets PyBaMM's own "Maximum concentration in negative
electrode [mol.m-3]".
"""

import pybamm


def title(name: str) -> str:
    """A name with its first letter in upper case and the rest as it is, to
    start the name of a parameter or of a variable: "SEI" stays "SEI"."""
    return name[:1].upper() + name[1:]


class Parameters:
    """Makes the parameters of a model and keeps what each one is.

    Attributes
    ----------
    descriptions
        What each parameter is, under its name, in the order they were made.
    """

    def __init__(self):
        self.descriptions: dict[str, str] = {}

    def record(self, name: str, description: str) -> None:
        """Keep what the parameter called ``name`` is."""
        known = self.descriptions.setdefault(name, description)
        if known != description:
            msg = (
                f"Parameter {name!r} is given two meanings: {known!r} and "
                f"{description!r}"
            )
            raise ValueError(msg)

    def __call__(self, name: str, description: str) -> pybamm.Parameter:
        """The parameter called ``name``."""
        self.record(name, description)
        return pybamm.Parameter(name)

    def of_time(self, name: str, description: str) -> pybamm.FunctionParameter:
        """A parameter that may be a number or a function of time [s]."""
        self.record(name, description)
        return pybamm.FunctionParameter(name, {"Time [s]": pybamm.t})

    def function(
        self, name: str, description: str, inputs: dict
    ) -> pybamm.FunctionParameter:
        """A parameter that may be a number or a function of ``inputs``, which
        are the names and the values of its arguments, in order."""
        arguments = ", ".join(inputs)
        self.record(name, f"{description}. A number, or a function of: {arguments}")
        return pybamm.FunctionParameter(name, inputs)
