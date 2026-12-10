"""Steps 6 and 7: the SEI-free full cell and experiments on it."""

import itertools

import numpy as np
import pybamm
import pytest

from homogenised_sei.assembly import FullCell
from homogenised_sei.constitutive import LatticeGas, tortuosity_factor
from homogenised_sei.constitutive.thermodynamics import F
from homogenised_sei.parameters.lgm50_net import get_parameter_values

COARSE = {"x_n": 8, "x_s": 4, "x_p": 8, "r_n": 10, "r_p": 10}
T_END = 600  # [s]


def solve(model=None, t_end=T_END, n_times=7, var_pts=COARSE, **parameters):
    model = model or FullCell()
    values = model.default_parameter_values
    values.update(parameters)
    simulation = pybamm.Simulation(
        model,
        parameter_values=values,
        var_pts=var_pts,
        solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10),
    )
    return simulation.solve([0, t_end], t_interp=np.linspace(0, t_end, n_times))


@pytest.fixture(scope="module")
def discharge():
    """1C discharge of the default cell for ten minutes."""
    return solve()


@pytest.fixture(scope="module")
def rest():
    """The default cell left alone for an hour."""
    return solve(t_end=3600, **{"Current function [A]": 0.0})


# Construction -------------------------------------------------------------------


def test_default_simulation_runs():
    solution = pybamm.Simulation(FullCell()).solve([0, 60])
    assert solution.termination == "final time"


def test_unknowns():
    def names(model):
        return {v.name for v in [*model.rhs, *model.algebraic]}

    common = {
        "Negative particle stoichiometry",
        "Positive particle stoichiometry",
        "Electrolyte occupancy",
        "Electrolyte electrostatic potential [V]",
        "Negative electrode potential [V]",
        "Positive electrode potential [V]",
        "Discharge capacity [A.h]",
    }
    currents = {
        "Negative electrode interfacial current density [A.m-2]",
        "Positive electrode interfacial current density [A.m-2]",
    }
    assert names(FullCell()) == common | currents
    assert names(FullCell(kinetics="explicit")) == common


def test_options_are_checked():
    with pytest.raises(ValueError, match="kinetics must be one of"):
        FullCell(kinetics="tafel")
    with pytest.raises(ValueError, match=r"arcsinh kinetics need alpha = 0\.5"):
        FullCell(alpha=0.3)


# Equilibrium --------------------------------------------------------------------


def test_initial_voltage_is_the_open_circuit_voltage(rest):
    # 4.213 V is the cell voltage quoted with the fitted open-circuit potentials
    assert rest["Voltage [V]"].entries[0] == pytest.approx(4.213, abs=1e-3)


def test_rest_from_the_equilibrium_chain_is_at_equilibrium(rest):
    assert rest.termination == "final time"
    voltage = rest["Voltage [V]"].entries
    np.testing.assert_allclose(voltage, voltage[0], rtol=0, atol=1e-10)
    j = rest["Interfacial current density [A.m-2]"].entries
    np.testing.assert_allclose(j, 0, atol=1e-9)
    for name in ("Negative", "Positive"):
        eta = rest[f"{name} electrode reaction overpotential [V]"].entries
        np.testing.assert_allclose(eta, 0, atol=1e-10)


# Conservation -------------------------------------------------------------------


def test_lithium_is_conserved(discharge):
    assert discharge.termination == "final time"
    total = discharge["Total lithium [mol]"].entries
    np.testing.assert_allclose(total, total[0], rtol=1e-12)
    # the electrodes exchange lithium through the electrolyte, which keeps its own
    in_electrolyte = discharge["Total lithium in electrolyte [mol]"].entries
    np.testing.assert_allclose(in_electrolyte, in_electrolyte[0], rtol=1e-11)


def test_lithium_leaves_the_negative_particles_at_the_rate_of_the_current(discharge):
    parameters = get_parameter_values()
    c = discharge["Negative particle concentration [mol.m-3]"]
    r = discharge["r_n [m]"].entries[:, 0, 0]
    edges = np.concatenate([[0], (r[1:] + r[:-1]) / 2, [1.5 * r[-1] - 0.5 * r[-2]]])
    shells = np.diff(edges**3) / edges[-1] ** 3
    mean = np.einsum("r,rxt->xt", shells, c.entries).mean(axis=0)
    volume = (
        parameters["Negative electrode thickness [m]"]
        * parameters["Electrode width [m]"]
        * parameters["Electrode height [m]"]
        * parameters["Negative electrode active material volume fraction"]
    )
    moles_lost = (mean[0] - mean) * volume
    np.testing.assert_allclose(moles_lost, 5.0 * discharge.t / F, rtol=1e-9, atol=1e-12)


def test_charge_is_conserved(discharge):
    parameters = get_parameter_values()
    i_app = 5.0 / (
        parameters["Electrode width [m]"] * parameters["Electrode height [m]"]
    )
    # all the current crosses the separator in the electrolyte ...
    i_e = discharge["Electrolyte current density [A.m-2]"]
    x_s = parameters["Negative electrode thickness [m]"] + 6e-6
    np.testing.assert_allclose(i_e(t=discharge.t, x=x_s), i_app, rtol=1e-8)
    # ... and none reaches the current collectors in it
    np.testing.assert_allclose(i_e.entries[[0, -1], :], 0, atol=1e-9)
    # the solid carries it there
    i_s_n = discharge["Negative electrode current density [A.m-2]"].entries
    i_s_p = discharge["Positive electrode current density [A.m-2]"].entries
    np.testing.assert_allclose(i_s_n[0], i_app, rtol=1e-8)
    np.testing.assert_allclose(i_s_p[-1], i_app, rtol=1e-8)
    np.testing.assert_allclose([i_s_n[-1], i_s_p[0]], 0, atol=1e-8)


def test_discharge_capacity(discharge):
    capacity = discharge["Discharge capacity [A.h]"].entries
    np.testing.assert_allclose(
        capacity, 5.0 * discharge.t / 3600, rtol=1e-8, atol=1e-12
    )


def test_discharge_signs(discharge):
    # anodic in the negative electrode, cathodic in the positive
    j_n = discharge["Negative electrode interfacial current density [A.m-2]"].entries
    j_p = discharge["Positive electrode interfacial current density [A.m-2]"].entries
    assert np.all(j_n[:, 1:] > 0)
    assert np.all(j_p[:, 1:] < 0)
    voltage = discharge["Voltage [V]"].entries
    assert np.all(np.diff(voltage) < 0)
    assert 3.0 < voltage[-1] < voltage[0] < 4.22
    # salt builds up where lithium enters the electrolyte
    c_e = discharge["Electrolyte concentration [mol.m-3]"].entries[:, -1]
    assert c_e[0] > 1000 > c_e[-1]


# Options ------------------------------------------------------------------------


def test_arcsinh_and_explicit_kinetics_agree(discharge):
    explicit = solve(FullCell(kinetics="explicit"))
    for name in ("Voltage [V]", "Interfacial current density [A.m-2]"):
        np.testing.assert_allclose(
            explicit[name].entries, discharge[name].entries, rtol=1e-5, atol=1e-8
        )


def test_asymmetric_kinetics(discharge):
    asymmetric = solve(FullCell(kinetics="explicit", alpha=0.3))
    assert asymmetric.termination == "final time"
    difference = asymmetric["Voltage [V]"].entries - discharge["Voltage [V]"].entries
    assert 1e-4 < np.abs(difference[1:]).max() < 0.1


def test_exchange_current_density_may_be_a_function(discharge):
    def j0(c_e, c_s_surf, c_s_max, T):
        return 6.48 * (c_e / 1000) ** 0.5

    constant = "Negative electrode exchange-current density [A.m-2]"
    solution = solve(**{constant: j0})
    difference = solution["Voltage [V]"].entries - discharge["Voltage [V]"].entries
    assert 0 < np.abs(difference[1:]).max() < 0.05


def test_effective_property_rule_is_pluggable(discharge):
    # A more tortuous separator polarises the electrolyte more
    model = FullCell(electrolyte_efficiency={"separator": tortuosity_factor(5.0)})
    solution = solve(model)
    assert np.all(
        solution["Voltage [V]"].entries[1:] < discharge["Voltage [V]"].entries[1:]
    )


def test_mixing_functions_are_pluggable():
    lattice = LatticeGas(pybamm.Parameter("Lattice-gas interaction parameter [-]"))
    model = FullCell(mixing={"negative": lattice, "positive": lattice})
    solution = solve(
        model,
        **{
            "Lattice-gas interaction parameter [-]": 1.0,
            "Initial concentration in negative electrode [mol.m-3]": 0.8 * 29583.0,
            "Initial concentration in positive electrode [mol.m-3]": 0.3 * 51765.0,
            "Lower voltage cut-off [V]": 3.0,
        },
    )
    assert solution.termination == "final time"
    total = solution["Total lithium [mol]"].entries
    np.testing.assert_allclose(total, total[0], rtol=1e-12)


# Events -------------------------------------------------------------------------


@pytest.mark.parametrize("kinetics", ["arcsinh", "explicit"])
@pytest.mark.parametrize("margin", [1e-6, 1e-3])
def test_discharge_stops_at_a_bound_and_not_with_a_solver_error(kinetics, margin):
    # With the default diffusivity the positive particles fill up at the surface
    solution = solve(FullCell(kinetics=kinetics, bound_margin=margin), t_end=3600)
    assert solution.termination == (
        "event: Maximum positive particle surface stoichiometry"
    )
    surface = solution["Positive particle surface stoichiometry"].entries
    assert surface.max() == pytest.approx(1 - margin, abs=1e-7)


def test_voltage_cut_off():
    solution = solve(t_end=3600, **{"Lower voltage cut-off [V]": 3.8})
    assert solution.termination == "event: Minimum voltage [V]"
    assert solution["Voltage [V]"].entries[-1] == pytest.approx(3.8, abs=1e-6)


# Experiments --------------------------------------------------------------------

STEPS = [
    "Discharge at 1C for 5 minutes",
    "Rest for 10 minutes",
    "Charge at C/2 until 4.1 V",
    "Hold at 4.1 V until C/20",
    "Discharge at 5 W for 2 minutes",
]


def run_experiment(steps, model=None):
    simulation = pybamm.Simulation(
        model or FullCell(),
        experiment=pybamm.Experiment(steps),
        var_pts=COARSE,
        solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10),
    )
    solution = simulation.solve()
    return solution, [step for cycle in solution.cycles for step in cycle.steps]


@pytest.fixture(scope="module")
def experiment():
    return run_experiment(STEPS)


def test_experiment_runs_every_step(experiment):
    solution, steps = experiment
    assert solution.termination == "final time"
    assert len(steps) == len(STEPS)
    durations = [step.t[-1] - step.t[0] for step in steps]
    assert durations[0] == pytest.approx(300)
    assert durations[1] == pytest.approx(600)
    assert durations[4] == pytest.approx(120)


def test_constant_current_and_rest_steps(experiment):
    _, (discharge, rest, charge, _, _) = experiment
    np.testing.assert_allclose(discharge["Current [A]"].entries, 5.0)
    np.testing.assert_allclose(rest["Current [A]"].entries, 0.0, atol=1e-12)
    np.testing.assert_allclose(charge["Current [A]"].entries, -2.5)
    # the voltage relaxes upwards after a discharge
    assert np.all(np.diff(rest["Voltage [V]"].entries) > 0)


def test_charge_stops_at_the_voltage_and_the_hold_keeps_it(experiment):
    _, (_, _, charge, hold, _) = experiment
    assert "Voltage > 4.1 [V]" in charge.termination
    assert charge["Voltage [V]"].entries[-1] == pytest.approx(4.1, abs=1e-6)
    np.testing.assert_allclose(hold["Voltage [V]"].entries, 4.1, atol=1e-7)
    # the current decays to the cut-off, C/20 of a 5 A.h cell
    current = hold["Current [A]"].entries
    assert "C-rate cut-off" in hold.termination
    assert current[0] == pytest.approx(-2.5, rel=1e-3)
    assert current[-1] == pytest.approx(-0.25, abs=1e-6)
    assert np.all(np.diff(current) > 0)


def test_constant_power_step(experiment):
    _, (*_, power) = experiment
    np.testing.assert_allclose(power["Power [W]"].entries, 5.0, rtol=1e-7)
    np.testing.assert_allclose(
        power["Voltage [V]"].entries * power["Current [A]"].entries, 5.0, rtol=1e-7
    )


def test_experiment_conserves_lithium_and_counts_charge(experiment):
    solution, steps = experiment
    total = solution["Total lithium [mol]"].entries
    np.testing.assert_allclose(total, total[0], rtol=1e-12)
    # the state carries over from one step to the next
    in_particles = [s["Total lithium in particles [mol]"].entries for s in steps]
    for before, after in itertools.pairwise(in_particles):
        assert after[0] == pytest.approx(before[-1], rel=1e-12)
    # the discharge capacity is the integral of the current
    t, current = solution.t, solution["Current [A]"].entries
    integral = np.sum(np.diff(t) * (current[1:] + current[:-1]) / 2) / 3600
    capacity = solution["Discharge capacity [A.h]"].entries[-1]
    assert capacity == pytest.approx(integral, rel=1e-3)


def test_experiment_with_explicit_kinetics_agrees(experiment):
    solution, _ = experiment
    explicit, _ = run_experiment(STEPS, FullCell(kinetics="explicit"))
    assert explicit.t[-1] == pytest.approx(solution.t[-1], rel=1e-5)
    assert explicit["Voltage [V]"].entries[-1] == pytest.approx(
        solution["Voltage [V]"].entries[-1], abs=1e-5
    )


def test_experiment_stops_at_a_bound_event():
    # The positive surface fills up long before 2.5 V with the default parameters
    solution, steps = run_experiment(["Discharge at 1C until 2.5 V", "Rest for 1 hour"])
    assert solution.termination == (
        "event: Maximum positive particle surface stoichiometry"
    )
    assert len(steps) == 1
