"""Write the solutions of the paper code against which the tests check the
library: full_system_sei_dfn_limit.npz, with its SEI switched off
(tests/test_full_system_sei.py), and full_system_sei_growth.npz, with its SEI
as in the paper, on a discharge, in storage and on a cycle
(tests/test_full_cell_sei.py); and full_system_sei_figures.npz, the runs behind
the figures of the paper (tests/test_paper_figures.py).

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


def simulation(values, refinement=1, xi=10, **kwargs):
    model = HomogenisedSEIDFN()
    var_pts = {k: n * refinement if "x" in k else n for k, n in BASE.items()}
    submeshes = dict(model.default_submesh_types)
    methods = dict(model.default_spatial_methods)
    for domain in ("negative particle", "positive particle"):
        submeshes[domain] = pybamm.Uniform1DSubMesh
        methods[domain] = pybamm.FiniteVolume()
    return pybamm.Simulation(
        model,
        parameter_values=values,
        var_pts=var_pts | {model.xi: xi},
        submesh_types=submeshes,
        spatial_methods=methods,
        solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10),
        **kwargs,
    )


def solve(refinement):
    values = pybamm.ParameterValues(get_parameter_values())
    values.update(NO_SEI)
    values["Negative electrode porosity"] = filled_negative_porosity(
        values["Negative electrode active material volume fraction"],
        values["Negative particle radius [m]"],
        L_SEI,
    )
    solution = simulation(values, refinement).solve([0, T_EVAL[-1]], t_interp=T_EVAL)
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


# The SEI as in the paper ----------------------------------------------------------

T_STORAGE = np.linspace(0, 30 * 86400, 31)  # a month at rest
CYCLE = [
    "Discharge at 1C for 30 minutes",
    "Rest for 10 minutes",
    "Charge at C/2 for 30 minutes",
]
GROWTH_OUTPUTS = {
    "voltage": "Voltage [V]",
    "thickness": "SEI thickness [m]",
    "y_inner": "SEI inner-face occupancy",
    "y_outer": "SEI outer-face occupancy",
    "j_form": "SEI formation current density [A.m-2]",
    "c_e": "Electrolyte concentration [mol.m-3]",
    "sto_n": "Negative particle surface stoichiometry",
    "porosity": "Negative electrode porosity",
    "bound": "Lithium bound in SEI since t=0 [mol.m-2]",
}

values = pybamm.ParameterValues(get_parameter_values())
growth = {"t_discharge": T_EVAL, "t_storage": T_STORAGE}
runs = {"discharge": simulation(values).solve([0, T_EVAL[-1]], t_interp=T_EVAL)}
at_rest = values.copy()
at_rest["Current function [A]"] = 0.0
runs["storage"] = simulation(at_rest).solve([0, T_STORAGE[-1]], t_interp=T_STORAGE)
runs["cycle"] = simulation(
    values, experiment=pybamm.Experiment(CYCLE, period="2 minutes")
).solve()
for run, solution in runs.items():
    assert solution.termination == "final time", (run, solution.termination)
    for key, name in GROWTH_OUTPUTS.items():
        growth[f"{key}_{run}"] = solution[name].entries
growth["t_cycle"] = runs["cycle"]["Time [s]"].entries
np.savez_compressed(HERE / "full_system_sei_growth.npz", **growth)
print("written", {k: np.shape(v) for k, v in growth.items()})


# The figures of the paper -----------------------------------------------------------
# Figure 2 is a month of daily use, which takes a minute or two; figure 3 is a
# year of storage against model B.

from homogenised_sei_pybamm import reduced  # noqa: E402

DAY = (
    "Discharge at C/3 for 1.5 hours",
    "Rest for 4 hours",
    "Charge at C/3 until 4.2 V",
    "Rest for 17 hours",
)
BALANCE = {
    "negative": "Lithium in negative particles [mol.m-2]",
    "positive": "Lithium in positive particles [mol.m-2]",
    "mobile": "Mobile lithium in SEI [mol.m-2]",
    "bound": "Lithium bound in SEI since t=0 [mol.m-2]",
    "electrolyte": "Lithium in electrolyte [mol.m-2]",
    "total": "Total lithium [mol.m-2]",
}
YEAR = 8760 * 3600.0
T_YEAR = np.linspace(0, YEAR, 1001)

figures = {"t_year": T_YEAR}
month = simulation(values, experiment=pybamm.Experiment([DAY] * 30)).solve()
assert month.termination == "final time", month.termination
figures["month_duration"] = month.t[-1]
for key, name in BALANCE.items():
    amount = month[name].entries
    figures[f"month_{key}"] = np.array([amount[0], amount[-1]])
figures["month_drift"] = np.abs(
    month[BALANCE["total"]].entries / month[BALANCE["total"]].entries[0] - 1
).max()
figures["month_thickness"] = month["X-averaged SEI thickness [m]"].entries[-1]

year = simulation(at_rest, xi=40).solve([0, YEAR], t_interp=T_YEAR)
assert year.termination == "final time", year.termination
figures["year_thickness"] = year["X-averaged SEI thickness [m]"].entries
figures["year_model_B"] = reduced.solve_model_B(
    reduced.ReducedCell(values), YEAR, len(T_YEAR)
)["L"]
np.savez_compressed(HERE / "full_system_sei_figures.npz", **figures)
print("written", {k: np.shape(v) for k, v in figures.items()})
