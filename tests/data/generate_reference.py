"""Write reference.npz: solutions of the cells that version 0.1.0 of this
library assembled by hand, against which the tests check the cells that are
now built from their definitions (tests/test_build_porous_stack.py and
tests/test_build_sei.py).

Those cells, ``FullCell`` and ``FullCellWithSEI``, were themselves checked
against the code of the paper (``full_system_sei``) and reproduced its
figures. They are no longer part of the library, so this script needs
version 0.1.0 of it:

    git worktree add ../pybamm-net-0.1.0 v0.1.0
    PYTHONPATH=../pybamm-net-0.1.0/src uv run python tests/data/generate_reference.py

The parameters are those of the set ``LGM50_NET`` of that version, which are
the parameters of the theory, with a layer added as in the set
``LGM50_NET_SEI`` of this one. The arrays are stored under the names that the
cells built from their definitions give their variables.
"""

from pathlib import Path

import numpy as np
import pybamm
from pybamm_net.reactions.sei2 import (
    ELECTRON_TRANSFER,
    FORMATION,
    ION_TRANSFER,
    reference_gibbs_energies,
)
from pybamm_net.species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE, SEI

from pybamm_net.assembly import FullCell, FullCellWithSEI
from pybamm_net.constitutive import (
    LatticeGas,
    RedlichKister,
    SolvationMixture,
    transference_number_without_coupling,
)
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.parameters.lgm50_net import get_parameter_values
from pybamm_net.reactions import log_activities

HERE = Path(__file__).resolve().parent
POINTS = {"x_n": 8, "x_s": 4, "x_p": 8, "r_n": 10, "r_p": 10}
STEPS = [
    "Discharge at 1C for 5 minutes",
    "Rest for 10 minutes",
    "Charge at C/2 until 4.1 V",
    "Hold at 4.1 V until C/20",
    "Discharge at 5 W for 2 minutes",
]
MONTH = 30 * 24 * 3600  # [s]

#: Names of the variables: those of the cells built from their definitions
#: against those of the cells assembled by hand.
CELL = {
    "Voltage [V]": "Voltage [V]",
    "Graphite occupancy of Li": "Negative particle stoichiometry",
    "NMC occupancy of Li": "Positive particle stoichiometry",
    "Electrolyte concentration of Li+ [mol.m-3]": "Electrolyte concentration [mol.m-3]",
    "Electrolyte electrostatic potential [V]": (
        "Electrolyte electrostatic potential [V]"
    ),
    "Electrolyte current density [A.m-2]": "Electrolyte current density [A.m-2]",
    "Interfacial current density [A.m-2]": "Interfacial current density [A.m-2]",
    "Graphite electrostatic potential [V]": "Negative electrode potential [V]",
    "NMC electrostatic potential [V]": "Positive electrode potential [V]",
    "Discharge capacity [A.h]": "Discharge capacity [A.h]",
    "Total Li in particles [mol]": "Total lithium in particles [mol]",
    "Total Li+ in electrolyte [mol]": "Total lithium in electrolyte [mol]",
}
WITH_SEI = {
    "Voltage [V]": "Voltage [V]",
    "SEI current density [A.m-2]": "SEI current density [A.m-2]",
    "SEI thickness [m]": "SEI thickness [m]",
    "SEI growth rate [m.s-1]": "SEI growth rate [m.s-1]",
    "SEI occupancy of Li+": "SEI occupancy",
    "SEI inner-face occupancy of Li+": "SEI inner-face occupancy",
    "SEI outer-face occupancy of Li+": "SEI outer-face occupancy",
    "SEI reduced potential [V]": "SEI reduced potential [V]",
    "SEI electrostatic potential [V]": "SEI potential [V]",
    "SEI electrostatic potential at inner face [V]": "SEI potential at inner face [V]",
    "SEI electrostatic potential at outer face [V]": "SEI potential at outer face [V]",
    "SEI outer-face specific area [m-1]": "SEI outer-face specific area [m-1]",
    "SEI intercalation current density [A.m-2]": (
        "SEI intercalation current density [A.m-2]"
    ),
    "Electron transfer current density [A.m-2]": (
        "SEI electron-transfer current density [A.m-2]"
    ),
    "Ion transfer current density [A.m-2]": "SEI ion-transfer current density [A.m-2]",
    "Formation current density [A.m-2]": "SEI formation current density [A.m-2]",
    "SEI intercalation overpotential [V]": "SEI intercalation overpotential [V]",
    "Ion transfer overpotential [V]": "SEI ion-transfer overpotential [V]",
    "Formation overpotential [V]": "SEI formation overpotential [V]",
    "Electrolyte volume fraction": "Electrolyte volume fraction",
    "Electrolyte concentration of Li+ [mol.m-3]": "Electrolyte concentration [mol.m-3]",
    "Electrolyte electrostatic potential [V]": (
        "Electrolyte electrostatic potential [V]"
    ),
    "Graphite occupancy of Li": "Negative particle stoichiometry",
    "NMC occupancy of Li": "Positive particle stoichiometry",
    "Graphite electrostatic potential [V]": "Negative electrode potential [V]",
    "Total Li+ in SEI [mol]": "Mobile lithium in SEI [mol]",
    "Total SEI product in SEI [mol]": "Lithium bound in SEI [mol]",
    "Total Li+ in electrolyte [mol]": "Total lithium in electrolyte [mol]",
}


def with_sei():
    """``LGM50_NET`` with a layer: 5 nm thick, half occupied, with two carriers
    that do not drag each other, ion transfer as fast as intercalation and
    formation 1e-4 of it. The Gibbs energies of its reactions come from the
    initial state, at which ion transfer and intercalation at the inner face
    are at equilibrium and formation is 6 R T / F above ion transfer."""
    values = dict(get_parameter_values())
    T = values["Reference temperature [K]"]
    c_sei, y_sei = 1000.0, 0.5
    diffusivity, conductivity = 1e-20, 7.5e-5  # the latter when half occupied
    molar_conductivity = conductivity / (c_sei * y_sei)
    j0 = values["Negative electrode exchange-current density [A.m-2]"]
    y_e = (
        values["Initial concentration in electrolyte [mol.m-3]"]
        / values["Maximum electrolyte concentration [mol.m-3]"]
    )
    sto = (
        values["Initial concentration in negative electrode [mol.m-3]"]
        / values["Maximum concentration in negative electrode [mol.m-3]"]
    )
    particle = RedlichKister(
        A=tuple(values[f"Negative electrode A{k} [-]"] for k in range(1, 14)),
        gamma=values["Negative enthalpy parameter [-]"],
        omega=values["Negative electrode omega [-]"],
    )
    liquid = SolvationMixture(values["Electrolyte solvation number [-]"])
    delta_g = reference_gibbs_energies(
        values["Negative electrode dimensionless reaction Gibbs energy [-]"],
        {
            ACTIVE_MATERIAL.name: log_activities(ACTIVE_MATERIAL, particle, sto),
            ELECTROLYTE.name: log_activities(ELECTROLYTE, liquid, y_e),
            SEI.name: log_activities(SEI, LatticeGas(), y_sei),
        },
        formation_affinity=6 * R * T / F,
        T=T,
    )
    return values | {
        "Maximum SEI concentration [mol.m-3]": c_sei,
        "Initial SEI occupancy [-]": y_sei,
        "Initial SEI thickness [m]": 5e-9,
        "SEI molar volume [m3.mol-1]": 9.585e-5 / 2,
        "SEI reference diffusivity [m2.s-1]": diffusivity,
        "Charge mobility in the SEI [m2.V-1.s-1]": molar_conductivity / F,
        "SEI cation transference number": transference_number_without_coupling(
            diffusivity, molar_conductivity, T
        ),
        "SEI ion-transfer exchange-current density [A.m-2]": j0,
        "SEI formation exchange-current density [A.m-2]": 1e-4 * j0,
        "SEI ion-transfer dimensionless reaction Gibbs energy [-]": float(
            delta_g[ION_TRANSFER.name]
        ),
        "SEI electron-transfer dimensionless reaction Gibbs energy [-]": float(
            delta_g[ELECTRON_TRANSFER.name]
        ),
        "SEI formation dimensionless reaction Gibbs energy [-]": float(
            delta_g[FORMATION.name]
        ),
    }


def simulation(model, values, points, solver, **kwargs):
    return pybamm.Simulation(
        model,
        parameter_values=pybamm.ParameterValues(values),
        var_pts=points,
        solver=pybamm.IDAKLUSolver(**solver),
        **kwargs,
    )


def stored(solution, names, run):
    return {f"{run}: {new}": solution[old].entries for new, old in names.items()} | {
        f"{run}: Time [s]": solution["Time [s]"].entries
    }


def main():
    tight = {"rtol": 1e-8, "atol": 1e-10}
    tighter = {"rtol": 1e-10, "atol": 1e-12}
    data = {}

    # The cell without a layer: ten minutes at 1C, and an experiment
    cell = FullCell(kinetics="explicit")
    values = get_parameter_values()
    t = np.linspace(0, 600, 7)
    discharge = simulation(cell, values, POINTS, tight).solve([0, 600], t_interp=t)
    data |= stored(discharge, CELL, "cell")
    experiment = pybamm.Experiment(STEPS)
    steps = simulation(cell, values, POINTS, tight, experiment=experiment).solve()
    steps = [step for cycle in steps.cycles for step in cycle.steps]
    data |= {
        "experiment: duration [s]": [step.t[-1] - step.t[0] for step in steps],
        "experiment: final voltage [V]": [
            step["Voltage [V]"].entries[-1] for step in steps
        ],
        "experiment: final discharge capacity [A.h]": [
            step["Discharge capacity [A.h]"].entries[-1] for step in steps
        ],
    }

    # The cell with a layer: a quarter of an hour at 1C, which is nearly as far
    # as these parameters go before the surface of the positive particles
    # fills, and a month of storage
    cell = FullCellWithSEI(properties="specific", kinetics="explicit")
    values = with_sei()
    points = POINTS | {"xi_n": 10}
    t = np.linspace(0, 900, 7)
    discharge = simulation(cell, values, points, tighter).solve([0, 900], t_interp=t)
    data |= stored(discharge, WITH_SEI, "layer")
    t = np.linspace(0, MONTH, 7)
    at_rest = values | {"Current function [A]": 0.0}
    storage = simulation(cell, at_rest, points, tighter).solve([0, MONTH], t_interp=t)
    data |= stored(storage, WITH_SEI, "storage")

    np.savez_compressed(HERE / "reference.npz", **data)
    for name, array in data.items():
        print(f"{name}: {np.shape(array)}")


if __name__ == "__main__":
    main()
