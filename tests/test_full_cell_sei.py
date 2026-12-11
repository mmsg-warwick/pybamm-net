"""Step 11: the full cell with an SEI on its negative particles, against the
paper code (full_system_sei) with its SEI as in the paper.

The reference solutions are stored in tests/data, written by
tests/data/generate_full_system_sei_reference.py, because the paper code is not
part of this repository.
"""

from pathlib import Path

import numpy as np
import pybamm
import pytest

import homogenised_sei
from homogenised_sei.assembly import FullCell, FullCellWithSEI
from homogenised_sei.constitutive import LatticeGas, SolvationMixture
from homogenised_sei.constitutive.thermodynamics import F, R
from homogenised_sei.parameters import FULL_SYSTEM_SEI_CONVERTED, from_full_system_sei
from homogenised_sei.parameters.chen2020_net_sei import get_parameter_values
from homogenised_sei.reactions import log_activities
from homogenised_sei.reactions.sei2 import (
    ELECTRON_TRANSFER,
    FORMATION,
    ION_TRANSFER,
    SEI_INTERCALATION,
    reference_gibbs_energies,
)
from homogenised_sei.species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE, SEI

ROOT = Path(__file__).resolve().parents[1]
GROWTH = np.load(ROOT / "tests/data/full_system_sei_growth.npz")
NO_SEI = np.load(ROOT / "tests/data/full_system_sei_dfn_limit.npz")
PAPER_CODE = ROOT / "docs/refs/full_system_sei/codes/src"
CYCLE = [
    "Discharge at 1C for 30 minutes",
    "Rest for 10 minutes",
    "Charge at C/2 for 30 minutes",
]
OUTPUTS = {
    "voltage": "Voltage [V]",
    "thickness": "SEI thickness [m]",
    "y_inner": "SEI inner-face occupancy",
    "y_outer": "SEI outer-face occupancy",
    "j_form": "SEI formation current density [A.m-2]",
    "c_e": "Electrolyte concentration [mol.m-3]",
    "sto_n": "Negative particle surface stoichiometry",
    "porosity": "Negative electrode porosity",
}


def simulation(values=None, model=None, **kwargs):
    return pybamm.Simulation(
        model or FullCellWithSEI(),
        parameter_values=values or pybamm.ParameterValues(get_parameter_values()),
        solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10),
        **kwargs,
    )


@pytest.fixture(scope="module")
def discharge():
    t = GROWTH["t_discharge"]
    return simulation().solve([0, t[-1]], t_interp=t)


@pytest.fixture(scope="module")
def storage():
    values = pybamm.ParameterValues(get_parameter_values())
    values["Current function [A]"] = 0.0
    t = GROWTH["t_storage"]
    return simulation(values).solve([0, t[-1]], t_interp=t)


@pytest.fixture(scope="module")
def cycle():
    experiment = pybamm.Experiment(CYCLE, period="2 minutes")
    return simulation(experiment=experiment).solve()


def differences(solution, run):
    """Largest differences from the paper code after t = 0."""
    return {
        key: np.abs(solution[name].entries - GROWTH[f"{key}_{run}"])[..., 1:].max()
        for key, name in OUTPUTS.items()
    }


# Gibbs energies and parameters ---------------------------------------------------


def test_reference_gibbs_energies_are_those_of_the_paper():
    """eq:gibbs of the paper, written out."""
    y_e, y_sei, kappa, T = 0.07, 0.4, 2.0, 298.15
    U_n, affinity = 0.12, 0.15
    f_e = np.log(y_e) - kappa * np.log(1 - 2 * y_e)
    f_sei = np.log(y_sei / (1 - y_sei))
    # the paper measures the mixing function of the particle from U = 0, this
    # library from the reference: U_n is the open-circuit potential there
    delta_g_intercalation = f_e - F * U_n / (R * T)
    delta_g = reference_gibbs_energies(
        delta_g_intercalation,
        {
            ACTIVE_MATERIAL.name: 0.0,
            ELECTROLYTE.name: log_activities(ELECTROLYTE, SolvationMixture(kappa), y_e),
            SEI.name: log_activities(SEI, LatticeGas(), y_sei),
        },
        affinity,
        T,
    )
    ion = f_e - f_sei
    intercalation = f_e - ion  # the paper's, against lithium at U = 0
    assert delta_g[ION_TRANSFER.name] == pytest.approx(ion)
    assert delta_g[SEI_INTERCALATION.name] == pytest.approx(
        intercalation - F * U_n / (R * T)
    )
    assert delta_g[ELECTRON_TRANSFER.name] == pytest.approx(
        F * U_n / (R * T) + 2 * f_sei - intercalation
    )
    assert delta_g[FORMATION.name] == pytest.approx(
        f_e + np.log(1 - 2 * y_e) + f_sei - F * affinity / (R * T)
    )


def test_reference_state_is_at_equilibrium():
    """At the initial state of the parameter set ion transfer sits at zero,
    intercalation at the inner face balances electron transfer, formation is
    6 RT/F above, and the layer adds nothing to the open-circuit potential."""
    values = pybamm.ParameterValues(get_parameter_values())
    model = FullCellWithSEI()
    y_sei = pybamm.Parameter("Initial SEI occupancy [-]")
    y_e = pybamm.Parameter(
        "Initial concentration in electrolyte [mol.m-3]"
    ) / pybamm.Parameter("Maximum electrolyte concentration [mol.m-3]")
    sto = model._initial_stoichiometry("negative")
    U = {
        name: values.evaluate(potential)
        for name, potential in model._sei_potentials(
            "negative", sto, y_sei, y_sei, y_e
        ).items()
    }
    thermal = R * 298.15 / F
    assert U[ION_TRANSFER.name] == pytest.approx(0, abs=1e-12)
    assert U[SEI_INTERCALATION.name] == pytest.approx(U[ELECTRON_TRANSFER.name])
    assert U[FORMATION.name] == pytest.approx(6 * thermal)
    cell = values.evaluate(model._equilibrium_potential("negative", y_e))
    assert U[ELECTRON_TRANSFER.name] + U[ION_TRANSFER.name] == pytest.approx(cell)


def test_parameter_set():
    values = get_parameter_values()
    assert homogenised_sei.parameter_sets["Chen2020_NET_SEI"] is get_parameter_values
    eps_s = values["Negative electrode active material volume fraction"]
    ratio = 1 + 5e-9 / values["Negative particle radius [m]"]
    # particles, layers and pores fill the electrode
    assert eps_s * ratio**3 + values["Negative electrode porosity"] == pytest.approx(1)
    assert values["SEI cation transference number"] == pytest.approx(1, abs=1e-6)
    for name in ("Negative", "Positive"):
        assert not callable(
            values[f"{name} electrode exchange-current density [A.m-2]"]
        )


def test_translation_of_the_sei():
    theirs = {
        "SEI total site concentration [mol.m-3]": 1000.0,
        "SEI molar conductivity [S.m2.mol-1]": 1.5e-7,
        "SEI chemical diffusivity [m2.s-1]": 1e-20,
        "SEI molar volume [m3.mol-1]": 4.8e-5,
        "Electron Gibbs energy step at particle|SEI [-]": 3.6,
        "SEI reference occupancy": 0.5,
    }
    assert from_full_system_sei(theirs) == {
        "Maximum SEI concentration [mol.m-3]": 1000.0,
        "Charge mobility in the SEI [m2.V-1.s-1]": 1.5e-7 / F,
        "SEI reference diffusivity [m2.s-1]": 1e-20,
        "SEI molar volume [m3.mol-1]": 4.8e-5,
        "SEI electron-transfer dimensionless reaction Gibbs energy [-]": 3.6,
    }
    assert len(FULL_SYSTEM_SEI_CONVERTED) == 1


@pytest.mark.skipif(not PAPER_CODE.exists(), reason="needs the paper code")
def test_translated_paper_set_is_the_parameter_set(monkeypatch):
    """The paper's parameter set, translated, has everything the model reads
    and the values of Chen2020_NET_SEI."""
    monkeypatch.syspath_prepend(str(PAPER_CODE))
    paper = pytest.importorskip(
        "homogenised_sei_pybamm.parameters.input.Chen2020_HomogenisedSEI"
    )
    translated = from_full_system_sei(paper.get_parameter_values())
    pybamm.ParameterValues(translated).process_model(FullCellWithSEI())
    ours = get_parameter_values()
    for name in set(translated) & set(ours):
        if isinstance(ours[name], float) and isinstance(translated[name], float):
            assert translated[name] == pytest.approx(ours[name], rel=1e-9), name
    assert {name for name in ours if "SEI" in name and name not in translated} <= set(
        pybamm.parameter_sets["Chen2020"]
    )


# The model -------------------------------------------------------------------------


def test_options():
    assert FullCellWithSEI().sei
    assert not FullCell().sei
    assert FullCellWithSEI().name == "Full cell with SEI"
    model = FullCell(properties="measured", sei=True, kinetics="explicit")
    assert "xi_n" in model.default_var_pts
    assert "negative particle SEI" in model.default_geometry
    assert homogenised_sei.models["FullCellWithSEI"] is FullCellWithSEI


def test_discharge_conserves_lithium(discharge):
    assert discharge.termination == "final time"
    total = discharge["Total lithium [mol]"].entries
    np.testing.assert_allclose(total, total[0], rtol=1e-12)
    parts = sum(
        discharge[f"Total lithium in {where} [mol]"].entries
        for where in ("particles", "electrolyte", "SEI")
    )
    np.testing.assert_allclose(parts, total, rtol=1e-14)
    in_layer = (
        discharge["Lithium bound in SEI [mol]"].entries
        + discharge["Mobile lithium in SEI [mol]"].entries
    )
    np.testing.assert_allclose(
        in_layer, discharge["Total lithium in SEI [mol]"].entries, rtol=1e-14
    )


def test_charge_crosses_the_layer(discharge):
    """What leaves the outer face of the layer entered through its inner one,
    as lithium or as electrons; on a discharge the electrons are few once the
    first transient is over."""
    j_outer = discharge["SEI outer-face current density [A.m-2]"].entries
    j_int = discharge["SEI intercalation current density [A.m-2]"].entries
    j_electron = discharge["SEI electron-transfer current density [A.m-2]"].entries
    ratio = (
        discharge["SEI outer-face specific area [m-1]"].entries
        / discharge["SEI outer-face specific area [m-1]"].entries[:, :1]
    )
    assert np.all(ratio >= 1)
    assert np.abs(j_electron[:, 5:]).max() < 1e-3 * np.abs(j_int[:, 5:]).max()
    # at t = 0 the particle has not yet answered: electrons carry everything
    assert np.abs(j_int[:, 0]).max() < 1e-9
    assert j_electron[:, 0] == pytest.approx(j_outer[:, 0], rel=1e-2)


def test_solved_potential_of_the_layer_is_the_closed_form(discharge):
    """The potential across the layer is that of potential_drop with the
    current through it: here the diffusion potential between its faces
    dominates, and the ohmic part is the rest."""
    values = get_parameter_values()
    t_plus = values["SEI cation transference number"]
    y_inner = discharge["SEI inner-face occupancy"].entries
    y_outer = discharge["SEI outer-face occupancy"].entries
    mixing = LatticeGas()
    diffusion = (
        -R * 298.15 / F * (2 * t_plus - 1) * (mixing.f(y_outer) - mixing.f(y_inner))
    )
    drop = discharge["SEI potential drop [V]"].entries
    ohmic = drop - diffusion
    # current flows outwards on discharge, so the ohmic part lowers the potential
    assert np.all(ohmic[:, 1:] < 0)
    assert np.abs(ohmic[:, 1:28]).max() < 2e-3
    assert np.abs(drop[:, 1:]).max() > 0.04


def test_formation_runs_one_way(discharge, cycle):
    for solution in (discharge, cycle):
        j_form = solution["SEI formation current density [A.m-2]"].entries
        # the gate is smooth: what it lets through the wrong way is negligible
        assert j_form.max() < 1e-3 * -j_form.min()
        thickness = solution["X-averaged SEI thickness [m]"].entries
        assert np.all(np.diff(thickness) > -1e-6 * np.ptp(thickness))


# Against the paper code ---------------------------------------------------------------


def test_discharge_matches_the_paper_code(discharge):
    """A 1C discharge. The voltage differs as it does without the SEI, at
    first order in the mesh of the cell; what belongs to the layer agrees
    closely."""
    difference = differences(discharge, "discharge")
    assert difference["voltage"] < 1e-3  # [V]
    assert difference["thickness"] < 1e-15  # [m], of a growth of 8e-12
    assert difference["y_inner"] < 1e-5
    assert difference["y_outer"] < 1e-5
    assert difference["j_form"] < 1e-8  # [A.m-2], of 5e-5
    assert difference["c_e"] < 0.5  # [mol.m-3], of 1000
    assert difference["sto_n"] < 1e-4
    assert difference["porosity"] < 1e-9


def test_storage_matches_the_paper_code(storage):
    """A month at rest, in which the layer grows from 5 nm to 39 nm."""
    assert storage.termination == "final time"
    thickness = storage["X-averaged SEI thickness [m]"].entries
    assert thickness[-1] > 7 * thickness[0]
    difference = differences(storage, "storage")
    assert difference["voltage"] < 1e-8  # [V]
    assert difference["thickness"] < 1e-13  # [m], of a growth of 3.4e-8
    assert difference["y_outer"] < 1e-7
    assert difference["j_form"] < 1e-10  # [A.m-2], of 4e-4
    assert difference["c_e"] < 1e-3  # [mol.m-3]
    assert difference["porosity"] < 1e-8
    total = storage["Total lithium [mol]"].entries
    np.testing.assert_allclose(total, total[0], rtol=1e-9)


def test_lithium_bound_in_storage_matches_the_paper_code(storage):
    values = get_parameter_values()
    area = values["Electrode width [m]"] * values["Electrode height [m]"]
    bound = storage["Lithium bound in SEI [mol]"].entries / area
    reference = GROWTH["bound_storage"]  # since t = 0 [mol.m-2]
    np.testing.assert_allclose(bound - bound[0], reference, atol=1e-6 * reference[-1])
    # the electrodes pay for it: the particles lose what the layer gains
    particles = storage["Total lithium in particles [mol]"].entries / area
    assert particles[0] - particles[-1] == pytest.approx(reference[-1], rel=0.05)


def test_cycle_matches_the_paper_code(cycle):
    """Discharge, rest and charge, driven by an experiment."""
    assert cycle.termination == "final time"
    np.testing.assert_allclose(cycle["Time [s]"].entries, GROWTH["t_cycle"])
    difference = differences(cycle, "cycle")
    assert difference["voltage"] < 1e-3  # [V]
    assert difference["thickness"] < 1e-14  # [m], of a growth of 1.8e-10
    assert difference["y_inner"] < 1e-4
    assert difference["j_form"] < 1e-7  # [A.m-2], of 2.6e-4
    assert difference["sto_n"] < 1e-4
    total = cycle["Total lithium [mol]"].entries
    np.testing.assert_allclose(total, total[0], rtol=1e-10)


# The layer switched off --------------------------------------------------------------


@pytest.fixture(scope="module")
def without_layer():
    """The cell with a layer of 0.1 nm that does not grow and offers no
    resistance, and the cell without a layer, on the same discharge."""
    values = pybamm.ParameterValues(get_parameter_values())
    thickness = 1e-10
    eps_s = values["Negative electrode active material volume fraction"]
    radius = values["Negative particle radius [m]"]
    values.update(
        {
            "SEI formation exchange-current density [A.m-2]": 1e-30,
            "SEI ion-transfer exchange-current density [A.m-2]": 1e3,
            "SEI reference diffusivity [m2.s-1]": 1e-12,
            "Charge mobility in the SEI [m2.V-1.s-1]": 1e-3 / F,
            "Initial SEI thickness [m]": thickness,
            "Negative electrode porosity": 1 - eps_s * (1 + thickness / radius) ** 3,
        }
    )
    t = NO_SEI["t"]
    with_layer = simulation(values).solve([0, t[-1]], t_interp=t)
    bare = FullCell(properties="measured", kinetics="explicit")
    return with_layer, simulation(values, bare).solve([0, t[-1]], t_interp=t)


def test_a_thin_fast_layer_is_the_cell_without_sei(without_layer):
    """After t = 0, at which the cell with the layer has a transient of its
    own: its intercalation current depends on compositions alone, so it starts
    from zero."""
    with_layer, bare = without_layer
    thickness = with_layer["SEI thickness [m]"].entries
    assert np.ptp(thickness) < 1e-20

    def difference(name):
        return np.abs(with_layer[name].entries - bare[name].entries)[..., 1:].max()

    assert difference("Voltage [V]") < 1e-4
    assert difference("Electrolyte electrostatic potential [V]") < 1e-4
    assert difference("Electrolyte concentration [mol.m-3]") < 0.5
    assert difference("Negative particle surface stoichiometry") < 2e-4
    assert difference("Positive particle surface stoichiometry") < 1e-6


def test_a_thin_fast_layer_matches_the_paper_code_without_sei(without_layer):
    """The stored reference of step 9. The compositions now agree more closely
    than those of the cell without a layer did, which shows that what was left
    there was the 0.1 nm layer of the paper code."""
    with_layer, _ = without_layer
    names = {
        "voltage": "Voltage [V]",
        "c_e": "Electrolyte concentration [mol.m-3]",
        "sto_n": "Negative particle surface stoichiometry",
        "sto_p": "Positive particle surface stoichiometry",
    }
    difference = {
        key: np.abs(with_layer[name].entries - NO_SEI[f"{key}_1"])[..., 1:].max()
        for key, name in names.items()
    }
    assert difference["voltage"] < 1e-3  # [V]
    assert difference["c_e"] < 0.05  # [mol.m-3]; 0.15 without a layer
    assert difference["sto_n"] < 1e-5  # 8e-5 without a layer
    assert difference["sto_p"] < 2e-6
