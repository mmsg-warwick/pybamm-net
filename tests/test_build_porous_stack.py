"""A cell built from its definition, against the cell assembled by hand."""

import numpy as np
import pybamm
import pytest

import pybamm_net as net
from pybamm_net import constitutive as laws_of
from pybamm_net.assembly import FullCell
from pybamm_net.constitutive.measured import evaluate
from pybamm_net.parameters.lgm50_net import get_parameter_values
from pybamm_net.reactions import gibbs_energy_from_ocp

T_END = 600  # [s]
STEPS = [
    "Discharge at 1C for 5 minutes",
    "Rest for 10 minutes",
    "Charge at C/2 until 4.1 V",
    "Hold at 4.1 V until C/20",
    "Discharge at 5 W for 2 minutes",
]
SOLVER = {"rtol": 1e-8, "atol": 1e-10}
OLD_POINTS = {"x_n": 8, "x_s": 4, "x_p": 8, "r_n": 10, "r_p": 10}
POINTS = {
    "x_negative_electrode": 8,
    "x_separator": 4,
    "x_positive_electrode": 8,
    "r_negative_particle": 10,
    "r_positive_particle": 10,
}
LAYERS = ["negative electrode", "separator", "positive electrode"]

lattice = net.Species("lattice", charge=1)
Li = net.Species("Li")
e = net.Species("e-", charge=-1)
solvent = net.Species("solvent")
Li_ion = net.Species("Li+", charge=1)
anion = net.Species("anion", charge=-1)

negative_particle = net.Region("negative particle")
positive_particle = net.Region("positive particle")
pores = net.Region("pores")

graphite = net.Phase("graphite", negative_particle, [lattice, Li, e])
nmc = net.Phase("NMC", positive_particle, [lattice, Li, e])
electrolyte = net.Phase("electrolyte", pores, [solvent, Li_ion, anion])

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


def stack(**changes):
    arguments = {
        "layers": LAYERS,
        "pores": pores,
        "spheres": {
            negative_particle: "negative electrode",
            positive_particle: "positive electrode",
        },
        "uniform_in_particle": [e],
    }
    return net.PorousStack(**(arguments | changes))


def cell(reactions=ANODIC, terminals=(graphite[e], nmc[e]), **changes):
    return net.Model(
        phases=changes.get("phases", [graphite, nmc, electrolyte]),
        reactions=reactions,
        constitutive=changes.get("constitutive", constitutive()),
        representation=changes.get("representation", stack()),
        terminals=terminals,
    )


def translated(**changes):
    """The parameter set of the cell assembled by hand, under the names that
    the definition above generates.

    The intercalation reactions of the old cell are written towards the
    particle, so their Gibbs energies have the other sign here.
    """
    old = get_parameter_values()
    new = dict(old)
    for side, phase in (("negative", "graphite"), ("positive", "NMC")):
        Side, Phase = side.capitalize(), net.builder.title(phase)
        reaction = f"{Side} intercalation"
        names = {
            f"Maximum concentration in {side} electrode [mol.m-3]": (
                f"Maximum concentration in {phase} [mol.m-3]"
            ),
            f"Initial concentration in {side} electrode [mol.m-3]": (
                f"Initial concentration in {phase} [mol.m-3]"
            ),
            f"{Side} particle reference diffusivity [m2.s-1]": (
                f"{Phase} reference diffusivity [m2.s-1]"
            ),
            f"{Side} electrode conductivity [S.m-1]": f"{Phase} conductivity [S.m-1]",
            f"{Side} electrode Bruggeman coefficient (electrode)": (
                f"{Side} electrode Bruggeman coefficient ({phase})"
            ),
            f"{Side} electrode exchange-current density [A.m-2]": (
                f"{reaction} exchange-current density [A.m-2]"
            ),
            f"{Side} enthalpy parameter [-]": f"{Phase} enthalpy parameter [-]",
            f"{Side} electrode omega [-]": f"{Phase} entropy parameter [-]",
        } | {
            f"{Side} electrode A{k} [-]": f"{Phase} Redlich-Kister coefficient {k} [-]"
            for k in range(1, 14)
            if f"{Side} electrode A{k} [-]" in old
        }
        new |= {name: old[old_name] for old_name, name in names.items()}
        new[f"{reaction} dimensionless reaction Gibbs energy [-]"] = -old[
            f"{Side} electrode dimensionless reaction Gibbs energy [-]"
        ]
        new[f"{reaction} charge-transfer coefficient [-]"] = 0.5
    new |= {
        "Maximum concentration in electrolyte [mol.m-3]": old[
            "Maximum electrolyte concentration [mol.m-3]"
        ],
        "Charge mobility in electrolyte [m2.V-1.s-1]": old[
            "Charge mobility in the electrolyte [m2.V-1.s-1]"
        ],
        "Transference number of Li+ in electrolyte": old["Cation transference number"],
    }
    return pybamm.ParameterValues(new | changes)


def solve(model, values=None, t_end=T_END, **changes):
    old = isinstance(model, FullCell)
    if values is None:
        values = model.default_parameter_values if old else translated()
    values.update(changes)
    simulation = pybamm.Simulation(
        model,
        parameter_values=values,
        var_pts=OLD_POINTS if old else POINTS,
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
def by_hand():
    """The cell assembled by hand, with the kinetics written as here."""
    return solve(FullCell(kinetics="explicit"))


# Against the cell assembled by hand ---------------------------------------------

SAME = {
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
}


@pytest.mark.parametrize("name", SAME)
def test_equal_to_the_cell_assembled_by_hand(discharge, by_hand, name):
    expected = by_hand[SAME[name]].entries
    scale = np.abs(expected).max()
    np.testing.assert_allclose(
        discharge[name].entries, expected, rtol=1e-9, atol=1e-9 * scale
    )


def test_close_to_the_cell_with_the_current_density_as_an_unknown(discharge):
    """The old cell solves for the current density by default; here it is the
    Butler-Volmer expression. The two agree to the tolerance of the solver."""
    expected = solve(FullCell())["Voltage [V]"].entries
    np.testing.assert_allclose(discharge["Voltage [V]"].entries, expected, atol=1e-6)


def test_total_amounts_are_those_of_the_cell_assembled_by_hand(discharge, by_hand):
    particles = (
        discharge["Total Li in graphite [mol]"].entries
        + discharge["Total Li in NMC [mol]"].entries
    )
    np.testing.assert_allclose(
        particles, by_hand["Total lithium in particles [mol]"].entries, rtol=1e-12
    )
    np.testing.assert_allclose(
        discharge["Total Li+ in electrolyte [mol]"].entries,
        by_hand["Total lithium in electrolyte [mol]"].entries,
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
    values = translated()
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
    values = translated(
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
    old = isinstance(model, FullCell)
    simulation = pybamm.Simulation(
        model,
        parameter_values=values or (None if old else translated()),
        experiment=pybamm.Experiment(STEPS),
        var_pts=OLD_POINTS if old else POINTS,
        solver=pybamm.IDAKLUSolver(**SOLVER),
    )
    solution = simulation.solve()
    return solution, [step for cycle in solution.cycles for step in cycle.steps]


@pytest.fixture(scope="module")
def experiment(built):
    return run_experiment(built)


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
    _, expected = run_experiment(FullCell(kinetics="explicit"))
    for step, old in zip(steps, expected, strict=True):
        assert step.t[-1] - step.t[0] == pytest.approx(old.t[-1] - old.t[0], rel=1e-6)
        assert step["Voltage [V]"].entries[-1] == pytest.approx(
            old["Voltage [V]"].entries[-1], abs=1e-6
        )
        assert step["Discharge capacity [A.h]"].entries[-1] == pytest.approx(
            old["Discharge capacity [A.h]"].entries[-1], abs=1e-8
        )


# Properties from measurements ---------------------------------------------------
#
# The laws are those of the theory, with coefficients that depend on the
# composition. A parameter set that tabulates measured properties is converted
# to them, and the conversion says whether it satisfies the second law.

OCCUPANCIES = np.linspace(0.005, 0.995, 199)
CONCENTRATIONS = np.linspace(10.0, 4000.0, 100)  # [mol.m-3]


def measured_cell():
    """The cell with the free energies of mixing of the active materials read
    off their open-circuit potentials."""
    measured = net.PhaseLaws(
        mixing=net.OpenCircuitPotential(Li, lattice),
        transport=[net.LatticeDiffusion(Li), net.Conduction(e), net.Immobile(lattice)],
    )
    return cell(constitutive=constitutive(laws={graphite: measured, nmc: measured}))


def converted(old):
    """A parameter set of measured properties, under PyBaMM's names, as the
    coefficients of the laws of the cell above; and whether each phase
    satisfies the second law with them."""
    new = dict(old)
    T = old["Reference temperature [K]"]
    c_tot = old["Maximum electrolyte concentration [mol.m-3]"]
    liquid = laws_of.SolvationMixture(old["Electrolyte solvation number [-]"])
    f_e_ref = liquid.f(
        old["Reference electrolyte concentration for OCP [mol.m-3]"] / c_tot
    )
    dissipative = {}
    for side, phase in (("negative", "graphite"), ("positive", "NMC")):
        Side, Phase = side.capitalize(), net.builder.title(phase)
        reaction = f"{Side} intercalation"
        U = old[f"{Side} electrode OCP [V]"]
        mixing = laws_of.from_ocp(U, T)
        c_max = old[f"Maximum concentration in {side} electrode [mol.m-3]"]
        D0 = laws_of.reference_diffusivity(
            old[f"{Side} particle diffusivity [m2.s-1]"], mixing
        )
        j0 = old[f"{Side} electrode exchange-current density [A.m-2]"]
        # what is left of the open-circuit potential once the mixing function
        # is taken from it belongs to the reaction, which is written here
        # away from the particle
        delta_g = -gibbs_energy_from_ocp(float(evaluate(U, 0.5)[0]), f_e_ref, T)
        new |= {
            f"{Phase} open-circuit potential [V]": U,
            f"{Phase} reference diffusivity [m2.s-1]": D0,
            f"Maximum concentration in {phase} [mol.m-3]": c_max,
            f"Initial concentration in {phase} [mol.m-3]": old[
                f"Initial concentration in {side} electrode [mol.m-3]"
            ],
            f"{Phase} conductivity [S.m-1]": old[
                f"{Side} electrode conductivity [S.m-1]"
            ],
            f"{Side} electrode Bruggeman coefficient ({phase})": old[
                f"{Side} electrode Bruggeman coefficient (electrode)"
            ],
            f"{reaction} exchange-current density [A.m-2]": (
                lambda c_s, c_e, T, j0=j0, c_max=c_max: j0(c_e, c_s, c_max, T)
            ),
            f"{reaction} dimensionless reaction Gibbs energy [-]": delta_g,
            f"{reaction} charge-transfer coefficient [-]": 0.5,
        }
        dissipative[phase] = laws_of.lattice_diffusion_is_dissipative(
            D0, mixing, OCCUPANCIES, T
        )
    t_plus = old["Cation transference number"]
    lambda_ = laws_of.charge_mobility(old["Electrolyte conductivity [S.m-1]"])
    D = laws_of.two_carrier_diffusivity(
        old["Electrolyte diffusivity [m2.s-1]"], liquid, c_tot
    )
    new |= {
        "Maximum concentration in electrolyte [mol.m-3]": c_tot,
        "Charge mobility in electrolyte [m2.V-1.s-1]": lambda_,
        "Electrolyte reference diffusivity [m2.s-1]": D,
        "Transference number of Li+ in electrolyte": t_plus,
    }
    dissipative["electrolyte"] = laws_of.two_carrier_is_dissipative(
        D, lambda_, t_plus, CONCENTRATIONS, T
    )
    return pybamm.ParameterValues(new), dissipative


@pytest.fixture(scope="module")
def chen2020():
    return dict(net.parameter_sets["Chen2020_NET"]())


def test_measured_properties_of_chen2020_satisfy_the_second_law(chen2020):
    _, dissipative = converted(chen2020)
    assert dissipative == {"graphite": True, "NMC": True, "electrolyte": True}


def test_measured_cell_is_that_assembled_by_hand(chen2020):
    """The cell of Chen et al. (2020) with its measured properties, against
    ``FullCell(properties="measured")``, which takes the measured curves as
    they are."""
    values, _ = converted(chen2020)
    solution = solve(measured_cell(), values, t_end=1800)
    by_hand = solve(
        FullCell(properties="measured", kinetics="explicit"),
        pybamm.ParameterValues(chen2020),
        t_end=1800,
    )
    np.testing.assert_allclose(
        solution["Voltage [V]"].entries, by_hand["Voltage [V]"].entries, atol=1e-7
    )
    for name, old in (
        ("Graphite occupancy of Li", "Negative particle stoichiometry"),
        ("NMC occupancy of Li", "Positive particle stoichiometry"),
        (
            "Electrolyte concentration of Li+ [mol.m-3]",
            "Electrolyte concentration [mol.m-3]",
        ),
        (
            "Electrolyte electrostatic potential [V]",
            "Electrolyte electrostatic potential [V]",
        ),
    ):
        expected = by_hand[old].entries
        np.testing.assert_allclose(
            solution[name].entries,
            expected,
            rtol=1e-6,
            atol=1e-6 * np.abs(expected).max(),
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
    constant = translated()[name]
    same = solve(cell(), translated(**{name: lambda c_s, c_e, T: constant + 0 * c_s}))
    np.testing.assert_allclose(
        same["Voltage [V]"].entries, discharge["Voltage [V]"].entries, atol=1e-10
    )
    c_e = translated()["Initial concentration in electrolyte [mol.m-3]"]
    other = solve(
        cell(),
        translated(**{name: lambda c_s, c_e_, T: constant * (c_e_ / c_e) ** 0.5}),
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
        "Negative particle radius [m]",
        "Positive particle radius [m]",
    }
    assert used | geometry == set(built.parameter_descriptions)
    assert set(built.parameter_descriptions) <= set(translated().keys())


def test_geometric_parameters_have_the_names_of_pybamm(built):
    chen = pybamm.ParameterValues("Chen2020")
    for name in (
        "Negative electrode thickness [m]",
        "Separator thickness [m]",
        "Negative electrode porosity",
        "Separator porosity",
        "Positive electrode active material volume fraction",
        "Positive particle radius [m]",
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
    assert "PorousStack: negative electrode, separator, positive electrode" in text
    assert "negative particle: spheres in the negative electrode" in text
    assert built.name == "graphite | separator | NMC"


# What is refused -----------------------------------------------------------------


def test_stack_needs_terminals():
    with pytest.raises(ValueError, match="needs terminals"):
        cell(terminals=None)


def test_single_particle_takes_no_terminals():
    reaction = net.Reaction("intercalation", ANODIC[0].equation)
    with pytest.raises(ValueError, match="no terminals"):
        net.Model(
            phases=[graphite, electrolyte],
            reactions=[reaction],
            constitutive=net.Constitutive(
                {
                    graphite: net.PhaseLaws(
                        mixing=net.LatticeGas(Li, lattice),
                        transport=[
                            net.LatticeDiffusion(Li),
                            net.Conduction(e),
                            net.Immobile(lattice),
                        ],
                    ),
                    electrolyte: constitutive().of_phase(electrolyte).laws,
                },
                defaults=DEFAULTS,
            ),
            representation=net.SingleParticle(negative_particle, pores),
            terminals=(graphite[e], electrolyte[Li_ion]),
        )


@pytest.mark.parametrize(
    ("terminals", "error", "message"),
    [
        ((graphite[e],), TypeError, "two species"),
        ((graphite[e], "NMC"), TypeError, "two species"),
        ((graphite[e], graphite[lattice]), ValueError, "same phase"),
        ((graphite[e], nmc[Li]), ValueError, "no charge"),
        (
            (graphite[e], net.Phase("other", net.Region("elsewhere"), [e])[e]),
            ValueError,
            "not a phase of the model",
        ),
    ],
)
def test_terminals_are_checked_by_the_definition(terminals, error, message):
    with pytest.raises(error, match=message):
        net.Definition([graphite, nmc, electrolyte], ANODIC, constitutive(), terminals)


def test_terminal_must_be_what_the_particles_conduct():
    with pytest.raises(ValueError, match="not the species that the particles"):
        cell(terminals=(graphite[e], electrolyte[Li_ion]))
    with pytest.raises(ValueError, match="not the species that the particles"):
        cell(terminals=(graphite[e], nmc[lattice]))


def test_potential_within_a_particle_is_not_built():
    with pytest.raises(NotImplementedError, match="uniform_in_particle"):
        cell(representation=stack(uniform_in_particle=[]))


def test_every_phase_needs_a_place():
    empty = stack(
        spheres={
            negative_particle: "negative electrode",
            positive_particle: "positive electrode",
            net.Region("filler"): "separator",
        }
    )
    with pytest.raises(ValueError, match="no phase in region 'filler'"):
        cell(representation=empty)
    with pytest.raises(ValueError, match=r"no place for the phases \['NMC'\]"):
        cell(
            representation=stack(spheres={negative_particle: "negative electrode"}),
            reactions=ANODIC[:1],
        )


def test_terminals_are_at_the_ends_of_the_stack():
    middle = stack(
        layers=["negative electrode", "positive electrode", "separator"],
    )
    with pytest.raises(ValueError, match="not at an end of the stack"):
        cell(representation=middle)


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"layers": "separator"}, TypeError, "names of the layers"),
        ({"layers": []}, ValueError, "at least one layer"),
        ({"layers": ["a", "a"], "spheres": {}}, ValueError, "different names"),
        ({"pores": "pores"}, TypeError, "needs Regions"),
        ({"spheres": {pores: "separator"}}, ValueError, "both the pores and spheres"),
        ({"spheres": {negative_particle: "anode"}}, ValueError, "not one of"),
        (
            {
                "spheres": {
                    negative_particle: "separator",
                    positive_particle: "separator",
                }
            },
            ValueError,
            "more than one region",
        ),
        ({"effective": 1.5}, TypeError, "a rule such as Bruggeman"),
        ({"uniform_in_particle": ["e-"]}, TypeError, "takes Species"),
    ],
)
def test_stack_is_checked(changes, error, message):
    with pytest.raises(error, match=message):
        stack(**changes)
