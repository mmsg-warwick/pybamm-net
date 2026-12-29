"""A cell built from its definition: what is derived, and against the cell
that version 0.1.0 assembled by hand, whose solutions are stored in
tests/data/reference.npz (written by tests/data/generate_reference.py)."""

from pathlib import Path

import numpy as np
import pybamm
import pytest

import pybamm_net as net
from pybamm_net import constitutive as laws_of
from pybamm_net.builder import Parameters, title
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.parameters import lgm50_net

REFERENCE = np.load(Path(__file__).parent / "data" / "reference.npz")

T_END = 600  # [s]
STEPS = [
    "Discharge at 1C for 5 minutes",
    "Rest for 10 minutes",
    "Charge at C/2 until 4.1 V",
    "Hold at 4.1 V until C/20",
    "Discharge at 5 W for 2 minutes",
]
SOLVER = {"rtol": 1e-8, "atol": 1e-10}
POINTS = {
    "x_negative_electrode": 8,
    "x_separator": 4,
    "x_positive_electrode": 8,
    "r_graphite_particle": 10,
    "r_NMC_particle": 10,
}


lattice = net.Species("lattice", charge=1)
Li = net.Species("Li")
e = net.Species("e-", charge=-1)
solvent = net.Species("solvent")
Li_ion = net.Species("Li+", charge=1)
anion = net.Species("anion", charge=-1)

graphite = net.Phase("graphite", [lattice, Li, e])
nmc = net.Phase("NMC", [lattice, Li, e])
electrolyte = net.Phase("electrolyte", [solvent, Li_ion, anion])

NEGATIVE = net.PorousLayer("negative electrode", [graphite, electrolyte])
SEPARATOR = net.PorousLayer("separator", [electrolyte])
POSITIVE = net.PorousLayer("positive electrode", [nmc, electrolyte])
GEOMETRY = net.Stack(NEGATIVE, SEPARATOR, POSITIVE)
RESOLUTION = {
    graphite: net.Spheres(micro=[Li], macro=[e]),
    nmc: net.Spheres(micro=[Li], macro=[e]),
    electrolyte: net.EffectiveMedium(macro=[Li_ion, anion]),
}

ANODIC = (
    net.Reaction(
        "negative intercalation", graphite[Li] >> electrolyte[Li_ion] + graphite[e]
    ),
    net.Reaction("positive intercalation", nmc[Li] >> electrolyte[Li_ion] + nmc[e]),
)
DEFAULTS = net.Defaults(
    mechanics=net.Incompressible(),
    charge=net.Electroneutral(),
    kinetics=net.ButlerVolmer(),
    volume=net.VolumeConserving(),
)


def solid(terms, transport=None):
    return net.PhaseLaws(
        mixing=net.RedlichKister(Li, lattice, terms=terms),
        transport=transport
        or [net.LatticeDiffusion(Li), net.Conduction(e), net.Immobile(lattice)],
    )


def constitutive(**changes):
    laws = {
        graphite: solid(13),
        nmc: solid(9),
        electrolyte: net.PhaseLaws(
            mixing=net.SolvationMixture(solvent, Li_ion, anion),
            transport=net.TwoCarrierTransport(Li_ion, anion, medium=solvent),
        ),
    }
    return net.Constitutive(laws | changes.get("laws", {}), defaults=DEFAULTS)


def multiscale(changes=None, **options):
    """The scale separation of the cell, with the entries of some phases
    changed."""
    return net.Multiscale(RESOLUTION | (changes or {}), **options)


def cell(reactions=ANODIC, terminals=(graphite[e], nmc[e]), **changes):
    return net.Model(
        geometry=changes.get("geometry", GEOMETRY),
        reactions=reactions,
        constitutive=changes.get("constitutive", constitutive()),
        representation=changes.get("representation", multiscale()),
        terminals=terminals,
        **{k: v for k, v in changes.items() if k in ("name", "solve_for")},
    )


def parameter_values(**changes):
    """The parameter set of the cell, ``LGM50_NET``, with changes."""
    return pybamm.ParameterValues(lgm50_net.get_parameter_values() | changes)


def as_in_v0_1_0() -> dict:
    """The diffusivities of the particles that give the law of version 0.1.0,
    whose stored solutions are the reference. It had the flux
    -c_max D0 y^2 (1 - y) grad mu, as SEI 1 and SEI 2 print it; the law is now
    -c_max D0 y (1 - y) grad mu, and a reference diffusivity that is the old
    one times the occupancy gives the old flux."""
    set_ = lgm50_net.get_parameter_values()

    def old(name):
        D0 = set_[name]
        return lambda y, T: D0 * y

    return {
        name: old(name)
        for name in (
            "Graphite reference diffusivity [m2.s-1]",
            "NMC reference diffusivity [m2.s-1]",
        )
    }


def solve(model, values=None, t_end=T_END, **changes):
    if values is None:
        values = parameter_values()
    values.update(changes)
    simulation = pybamm.Simulation(
        model,
        parameter_values=values,
        var_pts=POINTS,
        solver=pybamm.IDAKLUSolver(**SOLVER),
    )
    return simulation.solve([0, t_end], t_interp=np.linspace(0, t_end, 7))


@pytest.fixture(scope="module")
def built():
    return cell()


@pytest.fixture(scope="module")
def discharge(built):
    return solve(built)


@pytest.fixture(scope="module")
def stored(built):
    """The discharge whose solution is stored, with the law of version 0.1.0."""
    return solve(built, parameter_values(**as_in_v0_1_0()))


# Against the cell assembled by hand ---------------------------------------------

SAME = (
    "Voltage [V]",
    "Graphite occupancy of Li",
    "NMC occupancy of Li",
    "Electrolyte concentration of Li+ [mol.m-3]",
    "Electrolyte electrostatic potential [V]",
    "Electrolyte current density [A.m-2]",
    "Interfacial current density [A.m-2]",
    "Graphite electrostatic potential [V]",
    "NMC electrostatic potential [V]",
    "Discharge capacity [A.h]",
)


@pytest.mark.parametrize("name", SAME)
def test_equal_to_the_cell_assembled_by_hand(stored, name):
    # The stored solution was computed on one machine. On another system or
    # version of Python the solver takes other steps, and the two differ by
    # its tolerance (1e-8), amplified in the current densities, which follow
    # from differences of potentials: up to 1.5e-6 of the scale was seen.
    expected = REFERENCE[f"cell: {name}"]
    scale = np.abs(expected).max()
    np.testing.assert_allclose(
        stored[name].entries, expected, rtol=1e-5, atol=1e-5 * scale
    )


def test_total_amounts_are_those_of_the_cell_assembled_by_hand(stored):
    particles = (
        stored["Total Li in graphite [mol]"].entries
        + stored["Total Li in NMC [mol]"].entries
    )
    np.testing.assert_allclose(
        particles, REFERENCE["cell: Total Li in particles [mol]"], rtol=1e-12
    )
    np.testing.assert_allclose(
        stored["Total Li+ in electrolyte [mol]"].entries,
        REFERENCE["cell: Total Li+ in electrolyte [mol]"],
        rtol=1e-12,
    )


# What is derived -----------------------------------------------------------------


def test_lithium_is_conserved(discharge):
    total = sum(
        discharge[name].entries
        for name in (
            "Total Li in graphite [mol]",
            "Total Li in NMC [mol]",
            "Total Li+ in electrolyte [mol]",
        )
    )
    np.testing.assert_allclose(total, total[0], rtol=1e-9)
    # and it moves from one electrode to the other
    assert np.all(np.diff(discharge["Total Li in graphite [mol]"].entries) < 0)
    assert np.all(np.diff(discharge["Total Li in NMC [mol]"].entries) > 0)


def test_rest_starts_and_stays_at_equilibrium(built):
    """The initial potentials are those with every reaction at rest."""
    rest = solve(built, t_end=3600, **{"Current function [A]": 0.0})
    voltage = rest["Voltage [V]"].entries
    np.testing.assert_allclose(voltage, voltage[0], atol=1e-9)
    for reaction in ("Negative intercalation", "Positive intercalation"):
        overpotential = rest[f"{reaction} overpotential [V]"].entries
        np.testing.assert_allclose(overpotential, 0, atol=1e-9)


def test_discharge_signs(discharge):
    """Both reactions are written in the anodic direction: on discharge the
    negative one runs forwards and the positive one backwards."""
    assert np.all(np.diff(discharge["Voltage [V]"].entries) < 0)
    assert np.all(
        discharge["Negative intercalation current density [A.m-2]"].entries > 0
    )
    assert np.all(
        discharge["Positive intercalation current density [A.m-2]"].entries < 0
    )
    assert np.all(discharge["Negative intercalation rate [mol.m-2.s-1]"].entries > 0)


def test_a_reaction_may_be_written_in_either_direction(discharge):
    turned = (
        ANODIC[0],
        net.Reaction("positive intercalation", electrolyte[Li_ion] + nmc[e] >> nmc[Li]),
    )
    gibbs = "Positive intercalation dimensionless reaction Gibbs energy [-]"
    values = parameter_values()
    values[gibbs] = -values[gibbs]
    solution = solve(cell(reactions=turned), values)
    np.testing.assert_allclose(
        solution["Voltage [V]"].entries, discharge["Voltage [V]"].entries, atol=1e-9
    )
    np.testing.assert_allclose(
        solution["Positive intercalation current density [A.m-2]"].entries,
        -discharge["Positive intercalation current density [A.m-2]"].entries,
        rtol=1e-7,
    )


def test_terminals_set_the_reference_and_the_sign_of_the_current(discharge):
    """With the terminals the other way round, the positive electrode is the
    reference and a positive current leaves through the negative one: it
    charges the cell, and the voltage is that of the negative electrode."""
    swapped = cell(terminals=(nmc[e], graphite[e]))
    values = parameter_values(
        **{"Lower voltage cut-off [V]": -5.0, "Upper voltage cut-off [V]": 0.0}
    )
    solution = solve(swapped, values, **{"Current function [A]": -5.0})
    np.testing.assert_allclose(
        solution["Voltage [V]"].entries, -discharge["Voltage [V]"].entries, atol=1e-8
    )
    # the reference is at the current collector: within the electrode the
    # potential differs from it by the ohmic drop only
    assert np.abs(solution["NMC electrostatic potential [V]"].entries).max() < 0.05
    assert solution["Graphite electrostatic potential [V]"].entries.max() < -3.5


def test_voltage_cut_off(built):
    solution = solve(built, t_end=7200, **{"Lower voltage cut-off [V]": 3.6})
    assert solution.termination == "event: Minimum voltage [V]"
    assert solution["Voltage [V]"].entries[-1] == pytest.approx(3.6, abs=1e-6)


def test_stops_at_a_bound_of_a_mixing_function(built):
    solution = solve(built, t_end=7200, **{"Lower voltage cut-off [V]": 0.0})
    assert solution.termination.startswith("event:")
    assert "occupancy" in solution.termination


# Experiments ---------------------------------------------------------------------


def run_experiment(model, values=None):
    simulation = pybamm.Simulation(
        model,
        parameter_values=values or parameter_values(),
        experiment=pybamm.Experiment(STEPS),
        var_pts=POINTS,
        solver=pybamm.IDAKLUSolver(**SOLVER),
    )
    solution = simulation.solve()
    return solution, [step for cycle in solution.cycles for step in cycle.steps]


@pytest.fixture(scope="module")
def experiment(built):
    return run_experiment(built, parameter_values(**as_in_v0_1_0()))


def test_experiment_runs_every_step(experiment):
    solution, steps = experiment
    assert solution.termination == "final time"
    assert len(steps) == len(STEPS)
    discharge, rest, charge, hold, power = steps
    np.testing.assert_allclose(discharge["Current [A]"].entries, 5.0)
    np.testing.assert_allclose(rest["Current [A]"].entries, 0.0, atol=1e-12)
    np.testing.assert_allclose(charge["Current [A]"].entries, -2.5)
    assert charge["Voltage [V]"].entries[-1] == pytest.approx(4.1, abs=1e-6)
    np.testing.assert_allclose(hold["Voltage [V]"].entries, 4.1, atol=1e-7)
    np.testing.assert_allclose(power["Power [W]"].entries, 5.0, rtol=1e-7)


def test_experiment_is_that_of_the_cell_assembled_by_hand(experiment):
    _, steps = experiment
    np.testing.assert_allclose(
        [step.t[-1] - step.t[0] for step in steps],
        REFERENCE["experiment: duration [s]"],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        [step["Voltage [V]"].entries[-1] for step in steps],
        REFERENCE["experiment: final voltage [V]"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        [step["Discharge capacity [A.h]"].entries[-1] for step in steps],
        REFERENCE["experiment: final discharge capacity [A.h]"],
        atol=1e-8,
    )


# A free energy of mixing from a measurement -----------------------------------------


def measured_cell():
    """The cell with the free energies of mixing of the active materials read
    off their open-circuit potentials."""
    measured = net.PhaseLaws(
        mixing=net.MeasuredMixing(Li, lattice),
        transport=[net.LatticeDiffusion(Li), net.Conduction(e), net.Immobile(lattice)],
    )
    return cell(constitutive=constitutive(laws={graphite: measured, nmc: measured}))


def measured_values():
    """The parameter set of the cell with, in place of the Redlich-Kister
    coefficients of each active material, the open-circuit potential that
    they give against lithium in the electrolyte as it starts. Its level
    belongs to the reaction, and is taken from its Gibbs energy."""
    values = lgm50_net.get_parameter_values()
    T = values["Reference temperature [K]"]
    liquid = laws_of.SolvationMixture(values["Electrolyte solvation number [-]"])
    f_ref = liquid.f(
        values["Initial concentration in electrolyte [mol.m-3]"]
        / values["Maximum concentration in electrolyte [mol.m-3]"]
    )
    for Phase, side, terms in (("Graphite", "Negative", 13), ("NMC", "Positive", 9)):
        mixing = laws_of.RedlichKister(
            A=tuple(
                values.pop(f"{Phase} Redlich-Kister coefficient {k} [-]")
                for k in range(1, terms + 1)
            ),
            gamma=values.pop(f"{Phase} enthalpy parameter [-]"),
            omega=values.pop(f"{Phase} entropy parameter [-]"),
        )
        gibbs_energy = f"{side} intercalation dimensionless reaction Gibbs energy [-]"
        delta_g = values[gibbs_energy]

        def potential(y, mixing=mixing, delta_g=delta_g):
            return R * T / F * (delta_g + f_ref - mixing.f(y))

        values[f"{Phase} open-circuit potential [V]"] = potential
        values[gibbs_energy] = F * potential(0.5) / (R * T) - f_ref
    return pybamm.ParameterValues(values)


@pytest.fixture(scope="module")
def measured():
    return solve(measured_cell(), measured_values())


@pytest.mark.parametrize(
    "name",
    [
        "Voltage [V]",
        "Graphite occupancy of Li",
        "NMC occupancy of Li",
        "Electrolyte concentration of Li+ [mol.m-3]",
        "Electrolyte electrostatic potential [V]",
    ],
)
def test_measured_mixing_gives_the_cell_of_the_law_it_was_measured_on(
    discharge, measured, name
):
    """An open-circuit potential holds the free energy of mixing: the cell
    that reads it off the curve is the one whose law gave the curve, to the
    tolerance of the solver."""
    expected = discharge[name].entries
    np.testing.assert_allclose(
        measured[name].entries, expected, rtol=1e-6, atol=1e-6 * np.abs(expected).max()
    )


def test_parameters_of_the_measured_cell_say_what_they_are_functions_of():
    described = measured_cell().parameter_descriptions
    potential = described["Graphite open-circuit potential [V]"]
    assert "A function of: Graphite occupancy of Li" in potential
    assert "belongs in the Gibbs energies of the reactions" in potential
    assert described["NMC reference diffusivity [m2.s-1]"].endswith(
        "A number, or a function of: NMC occupancy of Li, Temperature [K]"
    )
    assert described["Charge mobility in electrolyte [m2.V-1.s-1]"].endswith(
        "A number, or a function of: Electrolyte concentration of Li+ [mol.m-3], "
        "Temperature [K]"
    )
    # in the order of the phases in the equation of the reaction
    assert described[
        "Positive intercalation exchange-current density [A.m-2]"
    ].endswith(
        "A number, or a function of: Concentration of Li in NMC [mol.m-3], "
        "Concentration of Li+ in electrolyte [mol.m-3], Temperature [K]"
    )


def test_exchange_current_density_may_depend_on_the_composition(discharge):
    """A function that returns the constant gives the same cell, and one that
    depends on the composition another one."""
    name = "Negative intercalation exchange-current density [A.m-2]"
    constant = parameter_values()[name]
    same = solve(
        cell(), parameter_values(**{name: lambda c_s, c_e, T: constant + 0 * c_s})
    )
    np.testing.assert_allclose(
        same["Voltage [V]"].entries, discharge["Voltage [V]"].entries, atol=1e-10
    )
    c_e = parameter_values()["Initial concentration in electrolyte [mol.m-3]"]
    other = solve(
        cell(),
        parameter_values(**{name: lambda c_s, c_e_, T: constant * (c_e_ / c_e) ** 0.5}),
    )
    difference = other["Voltage [V]"].entries - discharge["Voltage [V]"].entries
    assert 1e-5 < np.abs(difference).max() < 1e-2


# Parameters ----------------------------------------------------------------------


def test_every_parameter_is_described(built):
    used = {parameter.name for parameter in built.parameters}
    geometry = {
        "Negative electrode thickness [m]",
        "Separator thickness [m]",
        "Positive electrode thickness [m]",
        "Graphite particle radius [m]",
        "NMC particle radius [m]",
    }
    assert used | geometry == set(built.parameter_descriptions)
    assert set(built.parameter_descriptions) <= set(parameter_values().keys())


def test_geometric_parameters_have_the_names_of_pybamm(built):
    chen = pybamm.ParameterValues("Chen2020")
    for name in (
        "Negative electrode thickness [m]",
        "Separator thickness [m]",
        "Negative electrode porosity",
        "Separator porosity",
        "Positive electrode active material volume fraction",
        "Negative electrode Bruggeman coefficient (electrolyte)",
        "Electrode width [m]",
        "Current function [A]",
        "Lower voltage cut-off [V]",
    ):
        assert name in built.parameter_descriptions
        assert name in chen


def test_physical_parameters_are_named_after_the_phases_and_reactions(built):
    for name in (
        "Maximum concentration in graphite [mol.m-3]",
        "Initial concentration in electrolyte [mol.m-3]",
        "NMC reference diffusivity [m2.s-1]",
        "NMC conductivity [S.m-1]",
        "Graphite Redlich-Kister coefficient 13 [-]",
        "NMC entropy parameter [-]",
        "Electrolyte solvation number [-]",
        "Charge mobility in electrolyte [m2.V-1.s-1]",
        "Transference number of Li+ in electrolyte",
        "Positive electrode Bruggeman coefficient (NMC)",
    ):
        assert name in built.parameter_descriptions
    gibbs = "Negative intercalation dimensionless reaction Gibbs energy [-]"
    assert (
        "Li|graphite >> Li+|electrolyte + e-|graphite"
        in (built.parameter_descriptions[gibbs])
    )


def test_model_prints_its_terminals_and_its_representation(built):
    text = str(built)
    assert "e-|graphite: the reference of the potential" in text
    assert "e-|NMC: a positive current leaves through it" in text
    assert "negative electrode: porous, of graphite, electrolyte" in text
    assert "separator: porous, of electrolyte" in text
    assert "graphite | electrolyte, in the negative electrode" in text
    assert "    negative intercalation" in text
    assert "graphite: Spheres(micro: Li; macro: e-), in the negative electrode" in text
    assert "electrolyte: EffectiveMedium(macro: Li+, anion)" in text
    assert built.name == "graphite | separator | NMC"


# What is refused -----------------------------------------------------------------


def test_stack_needs_terminals():
    with pytest.raises(ValueError, match="needs terminals"):
        cell(terminals=None)


@pytest.mark.parametrize(
    ("terminals", "error", "message"),
    [
        ((graphite[e],), TypeError, "two species"),
        ((graphite[e], "NMC"), TypeError, "two species"),
        ((graphite[e], graphite[lattice]), ValueError, "same phase"),
        ((graphite[e], nmc[Li]), ValueError, "no charge"),
        (
            (graphite[e], net.Phase("other", [e])[e]),
            ValueError,
            "not a phase of the model",
        ),
    ],
)
def test_terminals_are_checked_by_the_definition(terminals, error, message):
    with pytest.raises(error, match=message):
        net.Definition(GEOMETRY, ANODIC, constitutive(), terminals)


def test_terminal_must_be_what_the_particles_conduct():
    with pytest.raises(ValueError, match="not the species that the particles"):
        cell(terminals=(graphite[e], electrolyte[Li_ion]))
    with pytest.raises(ValueError, match="not the species that the particles"):
        cell(terminals=(graphite[e], nmc[lattice]))


def test_terminals_are_at_the_ends_of_the_stack():
    middle = net.Stack(NEGATIVE, POSITIVE, SEPARATOR)
    with pytest.raises(ValueError, match="not at an end of the stack"):
        cell(geometry=middle)


# The scale separation ------------------------------------------------------------


def test_every_phase_is_resolved():
    """Each phase of the geometry has one entry, and no other phase has."""
    without = {phase: how for phase, how in RESOLUTION.items() if phase != nmc}
    with pytest.raises(ValueError, match="does not say how NMC is resolved"):
        cell(representation=net.Multiscale(without))
    other = net.Phase("binder", [Li])
    with pytest.raises(ValueError, match="resolves binder, which is not in the geom"):
        cell(representation=multiscale({other: net.EffectiveMedium()}))


def test_the_scale_of_every_species_that_moves_is_stated():
    """Nothing about the scales is assumed: a species that a law moves needs
    one, and a species that does not move has none."""
    with pytest.raises(ValueError, match="scale on which e- of phase 'graphite'"):
        cell(representation=multiscale({graphite: net.Spheres(micro=[Li])}))
    with pytest.raises(ValueError, match="scale on which Li, e- of phase 'NMC'"):
        cell(representation=multiscale({nmc: net.Spheres()}))
    with pytest.raises(ValueError, match="scale on which anion of phase 'electrol"):
        cell(
            representation=multiscale(
                {electrolyte: net.EffectiveMedium(macro=[Li_ion])}
            )
        )
    fixed = net.Spheres(micro=[Li, lattice], macro=[e])
    with pytest.raises(ValueError, match="lattice of phase 'graphite', which no tra"):
        cell(representation=multiscale({graphite: fixed}))
    solvent_too = net.EffectiveMedium(macro=[Li_ion, anion, solvent])
    with pytest.raises(ValueError, match="solvent of phase 'electrolyte', which no"):
        cell(representation=multiscale({electrolyte: solvent_too}))


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        # a potential that varies within a particle
        (net.Spheres(micro=[Li, e]), r"Conduction\(e-\).*microscale of Spheres"),
        # lithium that moves from particle to particle
        (net.Spheres(macro=[Li, e]), r"LatticeDiffusion\(Li\).*macroscale of Spheres"),
        # and on both scales
        (
            net.Spheres(micro=[Li], macro=[Li, e]),
            r"LatticeDiffusion\(Li\).*microscale and macroscale",
        ),
    ],
)
def test_scales_without_equations_are_not_built(entry, message):
    with pytest.raises(NotImplementedError, match=message):
        cell(representation=multiscale({graphite: entry}))


def test_what_a_multiscale_model_does_not_build_says_so():
    # a phase of spheres that is not resolved, or two effective media
    medium = net.EffectiveMedium(macro=[e])
    with pytest.raises(NotImplementedError, match="other than one effective medium"):
        cell(representation=multiscale({graphite: medium}))
    # an electrolyte in particles
    with pytest.raises(NotImplementedError, match=r"one effective medium \(none\)"):
        cell(representation=multiscale({electrolyte: net.Spheres(micro=[Li_ion])}))
    # a blend: two phases of spheres in a layer
    blend = net.Stack(
        net.PorousLayer(
            "negative electrode",
            [graphite, nmc, electrolyte],
            interfaces=[(graphite, electrolyte), (nmc, electrolyte)],
        ),
        SEPARATOR,
    )
    with pytest.raises(NotImplementedError, match="More than one phase of spheres"):
        multiscale().resolve(blend)
    # a bulk layer
    foil = net.Stack(net.BulkLayer("foil", graphite), SEPARATOR, POSITIVE)
    with pytest.raises(NotImplementedError, match="A bulk layer, such as 'foil'"):
        multiscale().resolve(foil)
    # a macroscale in more dimensions
    with pytest.raises(NotImplementedError, match="macroscale resolved as '3D'"):
        multiscale(macroscale="3D")
    # spheres in a layer without the medium around them
    dry = net.Stack(
        net.PorousLayer("negative electrode", [graphite]), SEPARATOR, POSITIVE
    )
    with pytest.raises(NotImplementedError, match="not in every layer"):
        multiscale().resolve(dry)


def test_spheres_must_meet_the_medium():
    apart = net.Stack(
        net.PorousLayer("negative electrode", [graphite, electrolyte], interfaces=[]),
        SEPARATOR,
        POSITIVE,
    )
    with pytest.raises(ValueError, match="Spheres of 'graphite' do not meet"):
        multiscale().resolve(apart)


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (lambda: net.Multiscale([graphite]), TypeError, "how each phase is resolved"),
        (
            lambda: net.Multiscale({"graphite": net.Spheres()}),
            TypeError,
            "resolves Phases",
        ),
        (
            lambda: net.Multiscale({graphite: "spheres"}),
            TypeError,
            "resolved as Spheres, Shells or an EffectiveMedium",
        ),
        (
            lambda: multiscale({graphite: net.Spheres(micro=[Li_ion])}),
            ValueError,
            "'Li\\+', which is not a species of phase 'graphite'",
        ),
        (lambda: multiscale(effective=1.5), TypeError, "a rule such as Bruggeman"),
        (lambda: net.Spheres(micro=Li), TypeError, "as a list"),
        (lambda: net.Spheres(micro=["Li"]), TypeError, "takes Species"),
        (lambda: net.Spheres(micro=[Li, Li]), ValueError, "names a species twice"),
        (
            lambda: net.EffectiveMedium(micro=[Li_ion]),
            ValueError,
            "EffectiveMedium has no microscale",
        ),
    ],
)
def test_scale_separation_is_checked(make, error, message):
    with pytest.raises(error, match=message):
        make()


# The model itself ----------------------------------------------------------------


def test_a_model_is_a_pybamm_model(built):
    assert isinstance(built, net.Model)
    assert isinstance(built, pybamm.BaseModel)
    assert cell(name="my cell").name == "my cell"
    assert isinstance(built.definition, net.Definition)
    assert built.phases == built.definition.phases == (graphite, electrolyte, nmc)
    assert built.reactions == ANODIC
    assert built.laws(electrolyte).laws.mixing == net.SolvationMixture(
        solvent, Li_ion, anion
    )
    assert str(built.unknowns[graphite]) == "occupancy of Li, potential"
    assert built.representation == multiscale()
    assert isinstance(built.default_solver, pybamm.IDAKLUSolver)


def test_parameters_of_a_reaction_state_its_equation(built):
    described = built.parameter_descriptions
    equation = "Li|graphite >> Li+|electrolyte + e-|graphite, as written"
    reaction = "Negative intercalation"
    for name in described:
        if name.startswith(reaction):
            assert equation in described[name]
    assert (
        "changes sign"
        in described[f"{reaction} dimensionless reaction Gibbs energy [-]"]
    )
    assert "swap" in described[f"{reaction} charge-transfer coefficient [-]"]
    assert (
        "does not depend on the direction"
        in described[f"{reaction} exchange-current density [A.m-2]"]
    )
    assert built.describe_parameters().splitlines()[:2] == [
        "Reference temperature [K]",
        "    Temperature of the model",
    ]


def test_title_keeps_capitals():
    assert title("graphite") == "Graphite"
    assert title("SEI") == "SEI"
    assert title("NMC grains") == "NMC grains"


def test_a_parameter_has_one_meaning():
    parameters = Parameters()
    assert parameters("a [m]", "a length").name == "a [m]"
    parameters("a [m]", "a length")
    with pytest.raises(ValueError, match="given two meanings"):
        parameters("a [m]", "another length")
    assert isinstance(
        parameters.of_time("b [V]", "a potential"), pybamm.FunctionParameter
    )
    assert list(parameters.descriptions) == ["a [m]", "b [V]"]


def test_a_definition_can_be_used_for_a_model(built, discharge):
    definition = net.Definition(GEOMETRY, ANODIC, constitutive(), (graphite[e], nmc[e]))
    model = net.Model.from_definition(definition, multiscale())
    assert model.definition is definition
    assert model.name == built.name
    np.testing.assert_array_equal(
        solve(model)["Voltage [V]"].entries, discharge["Voltage [V]"].entries
    )
    with pytest.raises(TypeError, match="built from a Definition"):
        net.Model.from_definition([graphite], multiscale())


def test_what_is_missing_is_reported_before_anything_is_built():
    laws = net.Constitutive(
        {electrolyte: constitutive().of_phase(electrolyte).laws}, defaults=DEFAULTS
    )
    with pytest.raises(net.IncompleteModelError, match=r"graphite: +no law of mixing"):
        cell(constitutive=laws)


def test_what_a_model_does_not_build_says_so():
    with pytest.raises(NotImplementedError, match="solve_for is reserved"):
        cell(solve_for={electrolyte: solvent})
    with pytest.raises(TypeError, match="Cannot build a model for"):
        cell(representation="spheres")
    with pytest.raises(TypeError, match="missing 1 required positional argument"):
        net.Model(GEOMETRY, [], constitutive())
    neutral = net.Reaction("exchange", graphite[Li] >> electrolyte[solvent])
    with pytest.raises(NotImplementedError, match="does not move charge"):
        cell(reactions=(neutral, ANODIC[1]))
