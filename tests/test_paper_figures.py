"""Step 12: the three figures of the paper, made with this library.

Figure 1 is the limit of a DFN model, against PyBaMM's. Figures 2 and 3 are
against numbers of the paper code (full_system_sei), stored in tests/data by
tests/data/generate_full_system_sei_reference.py. The tolerances are those the
brief states for the swap.
"""

from pathlib import Path

import numpy as np
import pybamm
import pytest

from homogenised_sei.assembly import FullCellWithSEI, GrowthLimitedSEI
from homogenised_sei.constitutive.thermodynamics import F
from homogenised_sei.parameters.chen2020_net_sei import get_parameter_values

FIGURES = np.load(Path(__file__).parent / "data/full_system_sei_figures.npz")
DAY = (
    "Discharge at C/3 for 1.5 hours",
    "Rest for 4 hours",
    "Charge at C/3 until 4.2 V",
    "Rest for 17 hours",
)


def parameter_values():
    return pybamm.ParameterValues(get_parameter_values())


def tight():
    return pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)


# Figure 1: the limit of a DFN model ---------------------------------------------


@pytest.fixture(scope="module")
def dfn_limit():
    """A 1C discharge with the layer removed by its parameters, and PyBaMM's
    DFN model on the same mesh: uniform finite volumes, 20 in each region and
    in each particle."""
    values = parameter_values()
    eps_s = values["Negative electrode active material volume fraction"]
    radius = values["Negative particle radius [m]"]
    values.update(
        {
            "SEI formation exchange-current density [A.m-2]": 1e-30,
            "SEI ion-transfer exchange-current density [A.m-2]": 1e3,
            "SEI reference diffusivity [m2.s-1]": 1e-12,
            "Charge mobility in the SEI [m2.V-1.s-1]": 1e-3 / F,
            "Initial SEI thickness [m]": 1e-10,
            "Negative electrode porosity": 1 - eps_s * (1 + 1e-10 / radius) ** 3,
        }
    )
    dfn_values = pybamm.ParameterValues("Chen2020")
    for name in (
        "Negative electrode exchange-current density [A.m-2]",
        "Positive electrode exchange-current density [A.m-2]",
        "Negative electrode porosity",
    ):
        dfn_values[name] = values[name]
    t = np.linspace(0, 3300, 331)
    model = FullCellWithSEI()
    ours = pybamm.Simulation(
        model,
        parameter_values=values,
        var_pts=model.default_var_pts | {"x_n": 20, "x_s": 20, "x_p": 20},
        solver=tight(),
    ).solve([0, t[-1]], t_interp=t)
    dfn = pybamm.lithium_ion.DFN()
    submeshes = dict(dfn.default_submesh_types)
    methods = dict(dfn.default_spatial_methods)
    for domain in submeshes:
        if domain != "current collector":
            submeshes[domain] = pybamm.Uniform1DSubMesh
            methods[domain] = pybamm.FiniteVolume()
    reference = pybamm.Simulation(
        dfn,
        parameter_values=dfn_values,
        var_pts=dfn.default_var_pts | {"r_n": 20, "r_p": 20},
        submesh_types=submeshes,
        spatial_methods=methods,
        solver=tight(),
    ).solve([0, t[-1]], t_interp=t)
    return t, ours, reference


def test_figure_1_voltage_is_that_of_the_dfn(dfn_limit):
    t, ours, dfn = dfn_limit
    apart = np.abs(ours["Voltage [V]"].entries - dfn["Voltage [V]"].entries)
    # the mesh gap of the two averages of the conductivity (brief, step 9)
    assert apart[t >= 10].max() < 1e-3
    # at t = 0 electrons carry the current, as in the paper code (0.113 V)
    assert apart[0] == pytest.approx(0.112, abs=5e-3)


def test_figure_1_electrolyte_is_that_of_the_dfn(dfn_limit):
    _, ours, dfn = dfn_limit
    x = np.linspace(0, 1.728e-4, 40)
    name = "Electrolyte concentration [mol.m-3]"
    assert np.abs(ours[name](t=3000, x=x) - dfn[name](t=3000, x=x)).max() < 0.1
    phi_dfn = dfn["Electrolyte potential [V]"](t=3000, x=x)
    against_lithium = ours["Electrolyte potential [V]"](t=3000, x=x)
    electrostatic = ours["Electrolyte electrostatic potential [V]"](t=3000, x=x)
    assert np.abs(against_lithium - phi_dfn).max() < 1e-3
    # the electrostatic potential is another quantity, some 22 mV away
    assert np.abs(electrostatic - phi_dfn).max() > 0.01


def test_figure_1_surfaces_are_those_of_the_dfn(dfn_limit):
    _, ours, dfn = dfn_limit
    for name in ("Negative", "Positive"):
        key = f"{name} particle surface stoichiometry"
        ours_mean = ours[key].entries.mean(axis=0)
        dfn_mean = dfn[key].entries.mean(axis=0)
        assert np.abs(ours_mean - dfn_mean)[1:].max() < 1e-4


# Figure 2: lithium over a month of daily use ------------------------------------


@pytest.mark.slow
def test_figure_2_month_of_daily_use_conserves_lithium():
    values = parameter_values()
    area = values["Electrode width [m]"] * values["Electrode height [m]"]
    month = pybamm.Simulation(
        FullCellWithSEI(),
        parameter_values=values,
        experiment=pybamm.Experiment([DAY] * 30, period="10 minutes"),
        solver=tight(),
    ).solve()
    assert month.t[-1] == pytest.approx(FIGURES["month_duration"], abs=10)
    total = month["Total lithium [mol]"].entries
    assert np.abs(total / total[0] - 1).max() < 1e-9

    def change(name):
        amount = month[name].entries / area
        return amount[-1] - amount[0]

    def paper(key):
        return FIGURES[f"month_{key}"][1] - FIGURES[f"month_{key}"][0]

    # lithium bound over the month: 20.95 mmol/m2 in both codes
    assert change("Lithium bound in SEI [mol]") == pytest.approx(
        paper("bound"), rel=5e-4
    )
    assert change("Mobile lithium in SEI [mol]") == pytest.approx(
        paper("mobile"), rel=2e-3
    )
    assert change("Total lithium in particles [mol]") == pytest.approx(
        paper("negative") + paper("positive"), rel=5e-4
    )
    assert abs(change("Total lithium in electrolyte [mol]")) < 1e-5
    thickness = month["X-averaged SEI thickness [m]"].entries[-1]
    assert thickness == pytest.approx(FIGURES["month_thickness"], rel=5e-4)


# Figure 3: a year of storage, and the reduced model B ---------------------------


@pytest.fixture(scope="module")
def model_B():
    t = FIGURES["t_year"]
    return pybamm.Simulation(GrowthLimitedSEI()).solve([0, t[-1]], t_interp=t)


def test_figure_3_year_of_storage_matches_the_paper_code(model_B):
    values = parameter_values()
    values["Current function [A]"] = 0.0
    t = FIGURES["t_year"]
    model = FullCellWithSEI()
    year = pybamm.Simulation(
        model,
        parameter_values=values,
        var_pts=model.default_var_pts | {"xi_n": 40},
        solver=tight(),
    ).solve([0, t[-1]], t_interp=t)
    thickness = year["X-averaged SEI thickness [m]"].entries
    np.testing.assert_allclose(thickness, FIGURES["year_thickness"], atol=1e-11)
    # 136.6 nm after a year, within 1.4 % of the growth of model B throughout
    assert thickness[-1] == pytest.approx(136.6e-9, abs=0.05e-9)
    reduced = model_B["SEI thickness [m]"].entries
    gap = np.abs(thickness - reduced) / (reduced[-1] - reduced[0])
    assert 0.01 < gap.max() < 0.015


def test_model_B_is_that_of_the_paper_code(model_B):
    thickness = model_B["SEI thickness [m]"].entries
    np.testing.assert_allclose(thickness, FIGURES["year_model_B"], atol=1e-12)
    assert thickness[-1] == pytest.approx(138.4e-9, abs=0.05e-9)


def test_model_B_conserves_lithium(model_B):
    """What the particle loses is in the layer: bound in its volume, and mobile
    at the occupancy of the outer face."""
    values = parameter_values()
    radius = values["Negative particle radius [m]"]
    c_max = values["Maximum concentration in negative electrode [mol.m-3]"]
    c_sei = values["Maximum SEI concentration [mol.m-3]"]
    molar_volume = values["SEI molar volume [m3.mol-1]"]
    thickness = model_B["SEI thickness [m]"].entries
    y_s = model_B["Negative particle stoichiometry"].entries
    y_eq = model_B["SEI outer-face occupancy"].entries
    assert np.ptp(y_eq) == 0
    particle = radius**3 * c_max * y_s / 3
    layer = ((radius + thickness) ** 3 - radius**3) / 3
    total = particle + layer * (1 / molar_volume + c_sei * y_eq)
    assert np.abs(total / total[0] - 1).max() < 1e-8
    assert y_s[-1] < y_s[0]


def test_model_B_grows_as_the_square_root_of_time(model_B):
    """While the layer is thin next to the particle and the particle has lost
    little, L^2 - L0^2 = 2 V D c [G(y_hat) - G(y_eq)] t / nu."""
    values = parameter_values()
    t = FIGURES["t_year"]
    thickness = model_B["SEI thickness [m]"].entries
    y_hat = model_B["SEI inner-face occupancy"].entries[0]
    y_eq = model_B["SEI outer-face occupancy"].entries[0]
    c_sei = values["Maximum SEI concentration [mol.m-3]"]
    molar_volume = values["SEI molar volume [m3.mol-1]"]
    rate = (
        2
        * molar_volume
        * values["SEI reference diffusivity [m2.s-1]"]
        * c_sei
        * (np.log(1 - y_eq) - np.log(1 - y_hat))
        / (1 + molar_volume * c_sei * y_eq)
    )
    early = slice(1, 30)  # the first eleven days
    parabolic = np.sqrt(thickness[0] ** 2 + rate * t[early])
    np.testing.assert_allclose(thickness[early], parabolic, rtol=0.02)
    assert np.all(np.diff(thickness) > 0)
    assert np.all(model_B["SEI growth rate [m.s-1]"].entries > 0)


def test_model_B_does_not_dissolve():
    """A layer whose inner face holds less lithium than its outer one would
    lose its product: the model holds it as it is."""
    values = parameter_values()
    key = "SEI formation dimensionless reaction Gibbs energy [-]"
    values[key] = values[key] + 40  # raises the occupancy of the outer face
    solution = pybamm.Simulation(GrowthLimitedSEI(), parameter_values=values).solve(
        [0, 3.0e7]
    )
    y_hat = solution["SEI inner-face occupancy"].entries
    y_eq = solution["SEI outer-face occupancy"].entries
    assert np.all(y_eq > y_hat)
    thickness = solution["SEI thickness [m]"].entries
    assert np.ptp(thickness) == 0
