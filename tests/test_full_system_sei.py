"""Step 9: the cell of the paper code (full_system_sei) in the names of this
library, and the library against the paper code with its SEI switched off.

The reference solution is stored in tests/data, written by
tests/data/generate_full_system_sei_reference.py, because the paper code is not
part of this repository.
"""

from pathlib import Path

import numpy as np
import pybamm
import pytest

import homogenised_sei
from homogenised_sei.assembly import FullCell
from homogenised_sei.parameters import (
    FULL_SYSTEM_SEI_DERIVED,
    FULL_SYSTEM_SEI_NAMES,
    from_full_system_sei,
)
from homogenised_sei.parameters.chen2020_net import get_parameter_values

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = np.load(ROOT / "tests/data/full_system_sei_dfn_limit.npz")
PAPER_CODE = ROOT / "docs/refs/full_system_sei/codes/src"
BASE = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20}
OUTPUTS = {
    "voltage": "Voltage [V]",
    "c_e": "Electrolyte concentration [mol.m-3]",
    "phi_e": "Electrolyte electrostatic potential [V]",
    "sto_n": "Negative particle surface stoichiometry",
    "sto_p": "Positive particle surface stoichiometry",
}


# The parameter set ---------------------------------------------------------------


def test_chen2020_net_is_chen2020_with_three_more_entries():
    values, chen = get_parameter_values(), pybamm.parameter_sets["Chen2020"]
    assert set(values) - set(chen) == {
        "Maximum electrolyte concentration [mol.m-3]",
        "Electrolyte solvation number [-]",
        "Reference electrolyte concentration for OCP [mol.m-3]",
    }
    assert all(
        values[name] is chen[name] or values[name] == chen[name] for name in chen
    )
    assert values["Maximum electrolyte concentration [mol.m-3]"] == 13000.0
    assert homogenised_sei.parameter_sets["Chen2020_NET"] is get_parameter_values


def test_chen2020_net_runs_the_measured_cell():
    simulation = pybamm.Simulation(
        FullCell(properties="measured"),
        parameter_values=pybamm.ParameterValues(get_parameter_values()),
    )
    solution = simulation.solve([0, 600])
    assert solution.termination == "final time"
    total = solution["Total lithium [mol]"].entries
    np.testing.assert_allclose(total, total[0], rtol=1e-12)


# The translation ---------------------------------------------------------------


def test_translation_renames_and_drops():
    theirs = {
        "Electrolyte total site concentration [mol.m-3]": 13000.0,
        "Electrolyte solvation number": 0.0,
        "Negative particle|SEI intercalation exchange-current density [A.m-2]": 0.6,
        "Intercalation reaction Gibbs energy [-]": -3.0,
        "Negative particle radius [m]": 5.86e-6,
        "SEI molar volume [m3.mol-1]": 4.8e-5,
    }
    assert from_full_system_sei(theirs) == {
        "Maximum electrolyte concentration [mol.m-3]": 13000.0,
        "Electrolyte solvation number [-]": 0.0,
        "Negative electrode exchange-current density [A.m-2]": 0.6,
        "Negative particle radius [m]": 5.86e-6,
        "SEI molar volume [m3.mol-1]": 4.8e-5,
    }
    assert not set(FULL_SYSTEM_SEI_NAMES) & set(FULL_SYSTEM_SEI_DERIVED)


@pytest.mark.skipif(not PAPER_CODE.exists(), reason="needs the paper code")
def test_translated_paper_set_is_the_chen2020_net_cell(monkeypatch):
    """The paper's parameter set, translated, has everything the measured cell
    reads, and differs from Chen2020_NET only where the paper says it does."""
    monkeypatch.syspath_prepend(str(PAPER_CODE))
    paper = pytest.importorskip(
        "homogenised_sei_pybamm.parameters.input.Chen2020_HomogenisedSEI"
    )
    translated = from_full_system_sei(paper.get_parameter_values())
    ours = get_parameter_values()

    model = FullCell(properties="measured")
    pybamm.ParameterValues(translated).process_model(model)  # nothing is missing

    different = {
        name
        for name in set(translated) & set(ours)
        if not callable(ours[name]) and translated[name] != ours[name]
    }
    assert different == {"Negative electrode porosity"}
    # functions there, constants here
    for name in ("Negative", "Positive"):
        assert callable(ours[f"{name} electrode exchange-current density [A.m-2]"])
    sto = np.linspace(0.05, 0.95, 7)
    for name in ("Negative electrode OCP [V]", "Positive electrode OCP [V]"):
        np.testing.assert_allclose(translated[name](sto), ours[name](sto), rtol=1e-12)


# Against the paper code, SEI switched off ---------------------------------------


def differences(refinement):
    """Largest differences from the reference after t = 0, at which the paper
    code has a transient of its own (its inner-face overpotential depends on
    compositions alone)."""
    values = pybamm.ParameterValues(get_parameter_values())
    values.update(
        {
            "Negative electrode porosity": float(REFERENCE["negative_porosity"]),
            "Negative electrode exchange-current density [A.m-2]": float(
                REFERENCE["j0_n"]
            ),
            "Positive electrode exchange-current density [A.m-2]": float(
                REFERENCE["j0_p"]
            ),
            "Maximum electrolyte concentration [mol.m-3]": float(REFERENCE["c_e_tot"]),
            "Electrolyte solvation number [-]": float(REFERENCE["solvation_number"]),
        }
    )
    t = REFERENCE["t"]
    simulation = pybamm.Simulation(
        FullCell(properties="measured"),
        parameter_values=values,
        var_pts={k: n * refinement if "x" in k else n for k, n in BASE.items()},
        solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10),
    )
    solution = simulation.solve([0, t[-1]], t_interp=t)
    assert solution.termination == "final time"
    return {
        key: np.abs(solution[name].entries - REFERENCE[f"{key}_{refinement}"])[
            ..., 1:
        ].max()
        for key, name in OUTPUTS.items()
    }


@pytest.fixture(scope="module")
def coarse():
    return differences(1)


@pytest.fixture(scope="module")
def fine():
    return differences(4)


def test_matches_the_paper_code_without_sei(coarse):
    """A 1C discharge on the paper code's default mesh. The potentials differ at
    first order in the mesh, as against PyBaMM's DFN: the paper code averages
    the conductivity as the DFN does."""
    assert coarse["voltage"] < 1e-3  # [V]
    assert coarse["phi_e"] < 1e-3  # [V]
    assert coarse["c_e"] < 0.5  # [mol.m-3], of 1000
    assert coarse["sto_n"] < 2e-4
    assert coarse["sto_p"] < 2e-5


def test_difference_from_the_paper_code_falls_with_the_mesh(coarse, fine):
    assert fine["voltage"] < 2e-4  # [V]
    assert fine["voltage"] < 0.3 * coarse["voltage"]
    assert fine["phi_e"] < 0.3 * coarse["phi_e"]
