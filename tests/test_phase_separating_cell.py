"""A full cell whose positive active material changes phase: an LFP-like
electrode against graphite."""

import numpy as np
import pybamm
import pytest

import pybamm_net
from pybamm_net.assembly import FullCell
from pybamm_net.constitutive import LatticeGas
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.parameters import lfp_like_net

MEASURED = {"negative": "measured", "electrolyte": "measured"}
#: Eight groups of particles across the positive electrode, each resolved
COARSE = {"x_n": 8, "x_s": 4, "x_p": 8, "r_n": 10, "r_p": 40}
CYCLE = [
    "Discharge at C/20 until 3.0 V",
    "Rest for 1 hour",
    "Charge at C/20 until 3.5 V",
]

VALUES = lfp_like_net.get_parameter_values()
T = VALUES["Reference temperature [K]"]
MIXING = LatticeGas(VALUES["Positive electrode interaction parameter [-]"])
#: Potential of the two-phase state against lithium [V], and how far from it
#: a uniform particle is when it reaches the spinodal [V]
U_TWO_PHASE = 3.3976
OVERSHOOT = R * T / F * MIXING.f(MIXING.spinodal()[0])


def separating(**kwargs):
    return FullCell(properties=MEASURED, phase_separating="positive", **kwargs)


def run(model, steps=None, var_pts=COARSE, **parameters):
    """Run an experiment, or a rest of one minute, on the LFP-like cell."""
    values = pybamm.ParameterValues(VALUES)
    values.update(parameters)
    simulation = pybamm.Simulation(
        model,
        parameter_values=values,
        experiment=pybamm.Experiment(steps) if steps else None,
        var_pts=var_pts,
        solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-8),
    )
    return simulation.solve() if steps else simulation.solve([0, 60])


def electrode_potential(step):
    """Potential of the positive electrode against lithium in the electrolyte
    next to it [V], averaged across the electrode, and the fraction of the
    step that has passed, by charge."""
    name = "Positive electrode surface potential difference [V]"
    potential = step[name].entries.mean(axis=0)
    charge = step["Discharge capacity [A.h]"].entries
    return potential, (charge - charge[0]) / (charge[-1] - charge[0])


def filling(step):
    """Mean stoichiometry of the particles at each point of the positive
    electrode, in time."""
    y = step["Positive particle stoichiometry"].entries
    edges = np.linspace(0, 1, y.shape[0] + 1)
    weights = np.diff(edges**3)
    return np.tensordot(weights, y, axes=(0, 0))


@pytest.fixture(scope="module")
def cycle():
    """A discharge, a rest and a charge at C/20."""
    return run(separating(), CYCLE)


@pytest.fixture(scope="module")
def monotone():
    """The same cycle of the same cell with an ideal lattice gas, which does
    not separate, in the positive electrode."""
    return run(
        separating(), CYCLE, **{"Positive electrode interaction parameter [-]": 0.0}
    )


# Construction -------------------------------------------------------------------


def test_options_are_checked():
    with pytest.raises(ValueError, match="phase_separating must be among"):
        FullCell(phase_separating="separator")
    with pytest.raises(ValueError, match="needs specific properties"):
        FullCell(properties="measured", phase_separating="positive")
    with pytest.raises(ValueError, match="cannot carry an SEI"):
        FullCell(sei=True, phase_separating=("negative",))


def test_unknowns():
    def names(model):
        return {v.name for v in [*model.rhs, *model.algebraic]}

    potential = "{} particle dimensionless chemical potential [-]"
    assert names(separating()) - names(FullCell(properties=MEASURED)) == {
        potential.format("Positive")
    }
    both = FullCell(phase_separating=("negative", "positive"))
    assert names(both) - names(FullCell()) == {
        potential.format("Negative"),
        potential.format("Positive"),
    }
    # the mixing function is the lattice gas of the interaction parameter
    assert separating().mixing["positive"] == LatticeGas(
        pybamm.Parameter("Positive electrode interaction parameter [-]")
    )
    # and the particles that separate get the points their interface needs
    assert separating().default_var_pts["r_p"] == 40
    assert both.default_var_pts["r_n"] == 40


def test_default_simulation_runs():
    solution = pybamm.Simulation(separating()).solve([0, 60])
    assert solution.termination == "final time"


def test_parameter_set():
    assert (
        pybamm_net.parameter_sets["LFP_like_NET"] is lfp_like_net.get_parameter_values
    )
    default = dict(separating().default_parameter_values)
    assert default == {k: v for k, v in VALUES.items() if k != "chemistry"}
    # the positive electrode of Prada2013, the rest of Chen2020_NET
    prada = pybamm.parameter_sets["Prada2013"]
    chen = pybamm_net.parameter_sets["Chen2020_NET"]()
    for name in lfp_like_net.FROM_PRADA2013:
        assert VALUES[name] == prada[name]
    assert VALUES["Positive particle reference diffusivity [m2.s-1]"] == 5.9e-18
    changed = {
        "Positive electrode thickness [m]",
        "Nominal cell capacity [A.h]",
        "Current function [A]",
        "Lower voltage cut-off [V]",
        "Upper voltage cut-off [V]",
    }
    for name, value in chen.items():
        if "ositive" not in name and name not in changed:
            assert VALUES[name] == value, name
    # the positive electrode holds the nominal capacity between the two phases
    lower, upper = MIXING.binodal()
    capacity = (
        (upper - lower)
        * VALUES["Maximum concentration in positive electrode [mol.m-3]"]
        * VALUES["Positive electrode active material volume fraction"]
        * VALUES["Positive electrode thickness [m]"]
        * VALUES["Electrode width [m]"]
        * VALUES["Electrode height [m]"]
        * F
        / 3600
    )
    assert capacity == pytest.approx(VALUES["Nominal cell capacity [A.h]"], rel=0.01)
    # the interface of the default set is resolved by the default mesh
    width = pybamm_net.constitutive.GradientEnergy(
        MIXING, VALUES["Positive particle gradient length [m]"]
    ).interface_width()
    cell = VALUES["Positive particle radius [m]"] / separating().default_var_pts["r_p"]
    assert width / cell > 2.4


def test_gibbs_energy_puts_the_two_phase_state_at_the_measured_plateau():
    # at rest the open-circuit potential of the positive electrode is that of
    # the two-phase state less (R T / F) f(y): the lithium-poor phase is above
    solution = run(separating(), **{"Current function [A]": 0.0})
    potential = solution["Positive electrode open-circuit potential [V]"].entries
    y_init = (
        VALUES["Initial concentration in positive electrode [mol.m-3]"]
        / VALUES["Maximum concentration in positive electrode [mol.m-3]"]
    )
    expected = U_TWO_PHASE - R * T / F * MIXING.f(y_init)
    np.testing.assert_allclose(potential, expected, atol=1e-4)
    assert pytest.approx(0.0367, abs=1e-4) == OVERSHOOT


# Conservation -------------------------------------------------------------------


def test_cycle_runs_to_its_cut_offs(cycle):
    assert [step.termination for step in cycle.cycles] == [
        "event: Voltage < 3.0 [V] [experiment]",
        "final time",
        "event: Voltage > 3.5 [V] [experiment]",
    ]
    discharged = cycle.cycles[0]["Discharge capacity [A.h]"].entries[-1]
    assert discharged == pytest.approx(4.06, abs=0.02)
    # the charge gives it back
    assert cycle["Discharge capacity [A.h]"].entries[-1] == pytest.approx(0, abs=0.03)


def test_lithium_is_conserved_through_the_cycle(cycle):
    total = cycle["Total lithium [mol]"].entries
    in_particles = cycle["Total lithium in particles [mol]"].entries
    # lithium moves between the electrodes through the electrolyte ...
    assert np.ptp(cycle["Total lithium in electrolyte [mol]"].entries) > 0
    assert np.ptp(in_particles) < 1e-3 * in_particles[0]
    # ... and none is lost
    np.testing.assert_allclose(total, total[0], rtol=1e-11)


def test_positive_particles_take_the_charge_that_passes(cycle):
    discharge = cycle.cycles[0]
    y = filling(discharge).mean(axis=0)
    capacity = (
        VALUES["Maximum concentration in positive electrode [mol.m-3]"]
        * VALUES["Positive electrode active material volume fraction"]
        * VALUES["Positive electrode thickness [m]"]
        * VALUES["Electrode width [m]"]
        * VALUES["Electrode height [m]"]
        * F
        / 3600
    )
    charge = discharge["Discharge capacity [A.h]"].entries
    np.testing.assert_allclose((y - y[0]) * capacity, charge, atol=1e-8)


# The plateau --------------------------------------------------------------------


def test_discharge_plateau_is_between_the_spinodal_and_the_two_phase_state(cycle):
    potential, passed = electrode_potential(cycle.cycles[0])
    plateau = potential[(passed > 0.2) & (passed < 0.8)]
    # The cell does not sit at the potential of the two-phase state. Particles
    # separate only at the spinodal, a group at a time, and those that wait
    # hold the electrode near the potential of the spinodal, 37 mV below.
    assert plateau.min() == pytest.approx(U_TWO_PHASE - OVERSHOOT, abs=3e-3)
    assert plateau.max() < U_TWO_PHASE
    # between two groups the potential recovers towards the two-phase state
    assert plateau.max() > U_TWO_PHASE - OVERSHOOT / 2
    # the mean is nearer the spinodal
    assert plateau.mean() < U_TWO_PHASE - OVERSHOOT / 2


def test_charge_plateau_mirrors_the_discharge(cycle):
    potential, passed = electrode_potential(cycle.cycles[2])
    plateau = potential[(passed > 0.2) & (passed < 0.8)]
    assert plateau.max() == pytest.approx(U_TWO_PHASE + OVERSHOOT, abs=3e-3)
    assert plateau.min() > U_TWO_PHASE
    assert plateau.mean() > U_TWO_PHASE + OVERSHOOT / 2


def test_charge_and_discharge_differ(cycle, monotone):
    def gap(solution):
        means = []
        for step in (solution.cycles[0], solution.cycles[2]):
            potential, passed = electrode_potential(step)
            means.append(potential[(passed > 0.2) & (passed < 0.8)].mean())
        return means[1] - means[0]

    # at C/20 the two differ by more than the overshoot of one spinodal
    assert OVERSHOOT < gap(cycle) < 2 * OVERSHOOT
    # which is not resistance: without the gap in the mixing function the two
    # are within 3 mV
    assert abs(gap(monotone)) < 3e-3


def test_monotone_cell_has_no_plateau(cycle, monotone):
    def fall(solution):
        """Fall of the potential from 20 to 80 % of the discharge [V], along
        the line fitted to it: the teeth of the plateau average out."""
        potential, passed = electrode_potential(solution.cycles[0])
        window = np.linspace(0.2, 0.8, 601)
        slope, _ = np.polyfit(window, np.interp(window, passed, potential), 1)
        return -0.6 * slope

    # an ideal lattice falls by about (R T / F) [f(0.8) - f(0.2)] = 71 mV
    assert fall(monotone) == pytest.approx(R * T / F * 2 * np.log(4), rel=0.1)
    # with the gap it has no trend: what the fit finds, 12 mV on eight groups
    # of particles, is the teeth
    assert abs(fall(cycle)) < 0.25 * fall(monotone)


def test_particles_separate_a_group_at_a_time(cycle):
    discharge = cycle.cycles[0]
    _, passed = electrode_potential(discharge)
    y = filling(discharge)
    lower, upper = MIXING.binodal()
    for fraction in (0.3, 0.5, 0.7):
        at = y[:, np.argmin(np.abs(passed - fraction))]
        full, waiting = at > upper - 0.03, at < MIXING.spinodal()[0] + 0.01
        # every group but one or two is either full or still waiting
        assert full.sum() + waiting.sum() >= len(at) - 2
        assert full.sum() == pytest.approx(fraction * len(at), abs=1.5)
        # and those that wait are past the binodal: metastable
        assert at[waiting].min() > lower


def test_teeth_of_the_plateau_shrink_with_the_groups_of_particles(cycle):
    # one tooth for each group of particles across the electrode: with twice
    # the groups the potential recovers half as far from the spinodal
    def teeth(solution):
        potential, passed = electrode_potential(solution.cycles[0])
        plateau = potential[(passed > 0.2) & (passed < 0.8)]
        return plateau.max() - plateau.min()

    finer = run(separating(), CYCLE[:1], COARSE | {"x_p": 16})
    assert teeth(cycle) > 0.030
    assert teeth(finer) < 0.6 * teeth(cycle)


def test_radial_mesh_of_forty_points_is_enough(cycle):
    # 2.5 cells across the interface; with five the plateau is the same
    finer = run(separating(), CYCLE[:1], COARSE | {"r_p": 80})
    potential, passed = electrode_potential(cycle.cycles[0])
    fine_potential, fine_passed = electrode_potential(finer.cycles[0])
    window = np.linspace(0.2, 0.8, 601)
    coarse = np.interp(window, passed, potential)
    fine = np.interp(window, fine_passed, fine_potential)
    assert abs(coarse.mean() - fine.mean()) < 5e-4
    assert abs(coarse.min() - fine.min()) < 5e-4


# The limit without a gap --------------------------------------------------------


def test_monotone_limit_is_the_present_cell():
    # Above the critical interaction parameter and without a gradient length,
    # the positive electrode is one with the open-circuit potential of the
    # lattice gas and the diffusivity D0 (1 - y) Gamma: the cell with measured
    # properties, which is built on the present Balance.
    beta = -1.0
    lattice = LatticeGas(beta)
    D0 = VALUES["Positive particle reference diffusivity [m2.s-1]"]

    def ocp(sto):
        return U_TWO_PHASE - R * T / F * lattice.f(sto)

    def diffusivity(sto, T):
        return D0 * (1 - sto) * lattice.Gamma(sto)

    steps = ["Discharge at C/5 for 2 hours", "Rest for 10 minutes"]
    new = run(
        separating(),
        steps,
        **{
            "Positive electrode interaction parameter [-]": beta,
            "Positive particle gradient length [m]": 0.0,
        },
    )
    present = run(
        FullCell(properties="measured"),
        steps,
        **{
            "Positive electrode OCP [V]": ocp,
            "Positive particle diffusivity [m2.s-1]": diffusivity,
        },
    )
    time = np.linspace(60, new.t[-1], 200)
    np.testing.assert_allclose(
        new["Voltage [V]"](time), present["Voltage [V]"](time), atol=1e-4
    )
    np.testing.assert_allclose(
        new["Positive particle stoichiometry"].entries[..., -1],
        present["Positive particle stoichiometry"].entries[..., -1],
        atol=1e-5,
    )


# Experiments --------------------------------------------------------------------


def test_experiment_steps():
    solution = run(
        separating(),
        [
            "Discharge at 1C for 20 minutes",
            "Rest for 10 minutes",
            "Charge at C/2 until 3.45 V",
            "Hold at 3.45 V until C/20",
            "Discharge at 8 W for 10 minutes",
        ],
    )
    assert [step.termination for step in solution.cycles] == [
        "final time",
        "final time",
        "event: Voltage > 3.45 [V] [experiment]",
        "event: C-rate cut-off [experiment]",
        "final time",
    ]
    discharge, rest, charge, hold, power = solution.cycles
    np.testing.assert_allclose(discharge["Current [A]"].entries, 4.0)
    np.testing.assert_allclose(rest["Current [A]"].entries, 0.0, atol=1e-12)
    np.testing.assert_allclose(charge["Current [A]"].entries, -2.0)
    np.testing.assert_allclose(hold["Voltage [V]"].entries, 3.45, atol=1e-6)
    assert hold["Current [A]"].entries[-1] == pytest.approx(-0.2, abs=1e-3)
    np.testing.assert_allclose(power["Power [W]"].entries, 8.0, rtol=1e-6)
    total = solution["Total lithium [mol]"].entries
    np.testing.assert_allclose(total, total[0], rtol=1e-11)
