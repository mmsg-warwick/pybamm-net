"""Write full_system_sei_dfn_limit.npz, the solution of the paper code with its
SEI switched off, against which tests/test_full_system_sei.py checks the
library.

The paper code is not part of this repository. Run this from the repository
root with a checkout of it under docs/refs/full_system_sei:

    uv run python tests/data/generate_full_system_sei_reference.py

The SEI is removed as in the paper code's own DFN-limit example: formation is
switched off, ion transfer and transport across the layer are made fast, and
the layer is thinned to 0.1 nm. The particles are put on uniform finite
volumes, which is what the paper code was written for (PyBaMM 26.8); from
PyBaMM 26.12 its inherited default is spectral.
"""

import sys
from pathlib import Path

import numpy as np
import pybamm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "docs/refs/full_system_sei/codes/src"))

from homogenised_sei_pybamm.models.input.HomogenisedSEIDFN import (  # noqa: E402
    HomogenisedSEIDFN,
)
from homogenised_sei_pybamm.parameters.input.Chen2020_HomogenisedSEI import (  # noqa: E402
    filled_negative_porosity,
    get_parameter_values,
)

T_EVAL = np.linspace(0, 3300, 34)
BASE = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20}
REFINEMENTS = (1, 4)
L_SEI = 1e-10  # [m]
NO_SEI = {
    "SEI formation exchange-current density [A.m-2]": 1e-30,
    "SEI ion-transfer exchange-current density [A.m-2]": 1e3,
    "SEI chemical diffusivity [m2.s-1]": 1e-12,
    "SEI molar conductivity [S.m2.mol-1]": 1e-3,
    "Initial SEI thickness [m]": L_SEI,
}
OUTPUTS = {
    "voltage": "Voltage [V]",
    "c_e": "Electrolyte concentration [mol.m-3]",
    "phi_e": "Electrolyte potential [V]",  # electrostatic
    "sto_n": "Negative particle surface stoichiometry",
    "sto_p": "Positive particle surface stoichiometry",
}


def solve(refinement):
    values = pybamm.ParameterValues(get_parameter_values())
    values.update(NO_SEI)
    values["Negative electrode porosity"] = filled_negative_porosity(
        values["Negative electrode active material volume fraction"],
        values["Negative particle radius [m]"],
        L_SEI,
    )
    model = HomogenisedSEIDFN()
    var_pts = {k: n * refinement if "x" in k else n for k, n in BASE.items()}
    submeshes = dict(model.default_submesh_types)
    methods = dict(model.default_spatial_methods)
    for domain in ("negative particle", "positive particle"):
        submeshes[domain] = pybamm.Uniform1DSubMesh
        methods[domain] = pybamm.FiniteVolume()
    simulation = pybamm.Simulation(
        model,
        parameter_values=values,
        var_pts=var_pts | {model.xi: 10},
        submesh_types=submeshes,
        spatial_methods=methods,
        solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10),
    )
    solution = simulation.solve([0, T_EVAL[-1]], t_interp=T_EVAL)
    assert solution.termination == "final time", solution.termination
    return values, solution


data = {"t": T_EVAL, "refinements": np.array(REFINEMENTS)}
for refinement in REFINEMENTS:
    values, solution = solve(refinement)
    for key, name in OUTPUTS.items():
        data[f"{key}_{refinement}"] = solution[name].entries
# What the cell differs in from the Chen2020 set
data["negative_porosity"] = values["Negative electrode porosity"]
data["j0_n"] = values[
    "Negative particle|SEI intercalation exchange-current density [A.m-2]"
]
data["j0_p"] = values["Positive electrode exchange-current density [A.m-2]"]
data["c_e_tot"] = values["Electrolyte total site concentration [mol.m-3]"]
data["solvation_number"] = values["Electrolyte solvation number"]
np.savez_compressed(HERE / "full_system_sei_dfn_limit.npz", **data)
print("written", {k: np.shape(v) for k, v in data.items()})
