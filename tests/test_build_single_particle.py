"""Step 14c: a definition built for one particle in a reservoir."""

import numpy as np
import pybamm
import pytest

import pybamm_net as net
from pybamm_net import constitutive
from pybamm_net.builder import Parameters, title
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.geometry import Domain
from pybamm_net.reactions import butler_volmer
from pybamm_net.species import Balance, Conservation, Exchange

LATTICE = net.Species("lattice", charge=1)
LI = net.Species("Li")
E = net.Species("e-", charge=-1)
SOLVENT = net.Species("solvent")
LI_ION = net.Species("Li+", charge=1)
ANION = net.Species("anion", charge=-1)

GRAPHITE = net.Phase("graphite", [LATTICE, LI, E])
ELECTROLYTE = net.Phase("electrolyte", [SOLVENT, LI_ION, ANION])
ANODIC = net.Reaction(
    "intercalation", GRAPHITE[LI] >> ELECTROLYTE[LI_ION] + GRAPHITE[E]
)
CATHODIC = net.Reaction(
    "intercalation", ELECTROLYTE[LI_ION] + GRAPHITE[E] >> GRAPHITE[LI]
)
GRAPHITE_LAWS = net.PhaseLaws(
    mixing=net.LatticeGas(LI, LATTICE),
    transport=[net.LatticeDiffusion(LI), net.Conduction(E), net.Immobile(LATTICE)],
)
ELECTROLYTE_LAWS = net.PhaseLaws(
    mixing=net.SolvationMixture(SOLVENT, LI_ION, ANION),
    transport=net.TwoCarrierTransport(LI_ION, ANION, medium=SOLVENT),
)
DEFAULTS = net.Defaults(
    mechanics=net.Incompressible(),
    charge=net.Electroneutral(),
    kinetics=net.ButlerVolmer(),
    volume=net.VolumeConserving(),
)
GEOMETRY = net.Stack(net.PorousLayer("electrode", [GRAPHITE, ELECTROLYTE]))
REPRESENTATION = net.SingleParticle(sphere=GRAPHITE, reservoir=ELECTROLYTE)

T, BETA, C_MAX, D_0, VOLTAGE = 298.15, 1.5, 3e4, 1e-14, 0.15
KAPPA, C_E, C_TOT = 4.0, 1000.0, 16910.0
DELTA_G, J_0, ALPHA, Y_0, RADIUS = 2.0, 2.0, 0.4, 0.8, 5e-6

VALUES = {
    "Reference temperature [K]": T,
    "Graphite lattice-gas interaction parameter [-]": BETA,
    "Maximum concentration in graphite [mol.m-3]": C_MAX,
    "Graphite reference diffusivity [m2.s-1]": D_0,
    "Voltage function [V]": VOLTAGE,
    "Electrolyte solvation number [-]": KAPPA,
    "Initial concentration in electrolyte [mol.m-3]": C_E,
    "Maximum concentration in electrolyte [mol.m-3]": C_TOT,
    "Intercalation dimensionless reaction Gibbs energy [-]": DELTA_G,
    "Intercalation exchange-current density [A.m-2]": J_0,
    "Intercalation charge-transfer coefficient [-]": ALPHA,
    "Initial concentration in graphite [mol.m-3]": Y_0 * C_MAX,
    "Graphite particle radius [m]": RADIUS,
}
TIMES = np.linspace(0, 3600, 13)


def particle(reaction=ANODIC, laws=None, representation=REPRESENTATION, **options):
    stated = {GRAPHITE: GRAPHITE_LAWS, ELECTROLYTE: ELECTROLYTE_LAWS}
    return net.Model(
        geometry=GEOMETRY,
        reactions=[reaction],
        constitutive=net.Constitutive(stated | (laws or {}), defaults=DEFAULTS),
        representation=representation,
        **options,
    )


def solve(model, values=None, points=None):
    simulation = pybamm.Simulation(
        model,
        parameter_values=pybamm.ParameterValues(VALUES | (values or {})),
        var_pts=points and {"r": points},
        solver=pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12),
    )
    return simulation.solve([0, TIMES[-1]], t_interp=TIMES)


@pytest.fixture(scope="module")
def built():
    return particle()


@pytest.fixture(scope="module")
def solution(built):
    return solve(built)


# Against the particle built by hand ----------------------------------------------


@pytest.fixture(scope="module")
def by_hand():
    """The same particle with the balances written out, as in the summary of
    the API before the redesign. Its reaction was written in the cathodic
    direction, so its Gibbs energy has the other sign."""
    domain = Domain.particle("negative particle", "r")
    mixing = constitutive.LatticeGas(beta=BETA)
    y = constitutive.occupancy("y", mixing, domain)
    f_e = constitutive.SolvationMixture(kappa=KAPPA).f(C_E / C_TOT)
    delta_g_cathodic = -DELTA_G
    U = R * T / F * (-delta_g_cathodic + f_e - mixing.f(pybamm.surf(y)))
    j = butler_volmer(J_0, VOLTAGE - U, T, ALPHA)
    diffusion = constitutive.LatticeDiffusion(mixing, C_MAX, D_0)
    conservation = Conservation()
    balance = conservation.add(
        Balance(
            "graphite",
            domain,
            y,
            diffusion.gradient_coefficient(y),
            site_concentration=C_MAX,
            exchanges=[Exchange(j / F)],
        )
    )
    model = pybamm.BaseModel()
    model.rhs = conservation.rhs
    model.boundary_conditions = conservation.boundary_conditions
    model.initial_conditions = {y: pybamm.Scalar(Y_0)}
    model.variables = {"y": y, "Mean y": balance.density / C_MAX, "j": j, "U": U}
    mesh = pybamm.Mesh(
        pybamm.Geometry(domain.geometry(0, RADIUS)),
        {domain.name: pybamm.Uniform1DSubMesh},
        {domain.spatial_variable: 20},
    )
    pybamm.Discretisation(mesh, {domain.name: pybamm.FiniteVolume()}).process_model(
        model
    )
    solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
    return solver.solve(model, [0, TIMES[-1]], t_interp=TIMES)


@pytest.mark.parametrize(
    ("built_name", "hand_name"),
    [
        ("Graphite occupancy of Li", "y"),
        ("Graphite mean occupancy of Li", "Mean y"),
        ("Intercalation current density [A.m-2]", "j"),
        ("Intercalation equilibrium potential [V]", "U"),
    ],
)
def test_equal_to_the_particle_built_by_hand(solution, by_hand, built_name, hand_name):
    expected = by_hand[hand_name].entries
    assert np.ptp(expected) > 0.01 * np.abs(expected).max()
    np.testing.assert_allclose(
        solution[built_name].entries, expected, rtol=1e-9, atol=1e-12
    )


def test_the_particle_comes_to_rest(solution):
    mean = solution["Graphite mean occupancy of Li"].entries
    current = solution["Intercalation current density [A.m-2]"].entries
    assert mean[0] == pytest.approx(Y_0)
    assert 0.05 < mean[-1] < 0.1
    assert current[0] > 100
    assert 0 < current[-1] < 0.1
    assert solution.termination == "final time"


# What is derived ----------------------------------------------------------------


def test_lithium_is_conserved_whatever_the_mesh():
    # d(mean y)/dt = -3 r / (c_max R) with r the rate of the reaction, exactly,
    # on any mesh; the integral of r is by the trapezium rule on many points
    times = np.linspace(0, 3600, 3601)
    simulation = pybamm.Simulation(
        particle(),
        parameter_values=pybamm.ParameterValues(
            VALUES | {"Intercalation exchange-current density [A.m-2]": 0.02}
        ),
        var_pts={"r": 5},
        solver=pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12),
    )
    solution = simulation.solve([0, 3600], t_interp=times)
    mean = solution["Graphite mean occupancy of Li"].entries
    rate = solution["Intercalation rate [mol.m-2.s-1]"].entries
    lost = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(times))])
    assert mean[0] - mean[-1] > 0.1
    # 6e-7 is the error of the trapezium rule; the change is 0.5
    np.testing.assert_allclose(
        mean, Y_0 - 3 * lost / (C_MAX * RADIUS), rtol=0, atol=2e-6
    )
    np.testing.assert_allclose(
        solution["Intercalation current density [A.m-2]"].entries, F * rate
    )


def test_a_reaction_turned_round_gives_the_same_model(solution):
    """Written in the cathodic direction, the Gibbs energy changes sign and the
    transfer coefficients swap. The lithium does the same; what is defined for
    the direction as written has the other sign."""
    values = {
        "Intercalation dimensionless reaction Gibbs energy [-]": -DELTA_G,
        "Intercalation charge-transfer coefficient [-]": 1 - ALPHA,
    }
    turned = solve(particle(CATHODIC), values)
    same = ["Graphite occupancy of Li", "Graphite mean occupancy of Li"]
    other_sign = [
        "Intercalation current density [A.m-2]",
        "Intercalation rate [mol.m-2.s-1]",
        "Intercalation overpotential [V]",
        "Intercalation equilibrium potential [V]",
    ]
    for name, sign in [(n, 1) for n in same] + [(n, -1) for n in other_sign]:
        np.testing.assert_allclose(
            turned[name].entries, sign * solution[name].entries, rtol=1e-9, atol=1e-12
        )


def test_potential_is_a_function_of_time(solution):
    def ramp(t):
        return VOLTAGE + 0.05 * t / 3600

    ramped = solve(particle(), {"Voltage function [V]": ramp})
    np.testing.assert_allclose(
        ramped["Voltage [V]"].entries, VOLTAGE + 0.05 * TIMES / 3600
    )
    assert (
        ramped["Graphite mean occupancy of Li"].entries[-1]
        < solution["Graphite mean occupancy of Li"].entries[-1]
    )


def test_events_stop_inside_the_domain_of_the_mixing_function(built):
    names = [event.name for event in built.events]
    assert names == [
        "Minimum Graphite occupancy of Li",
        "Maximum Graphite occupancy of Li",
        "Minimum surface Graphite occupancy of Li",
        "Maximum surface Graphite occupancy of Li",
    ]
    emptied = solve(built, {"Voltage function [V]": 1.0})
    assert emptied.termination.startswith("event: Minimum surface Graphite")
    assert emptied["Graphite surface occupancy of Li"].entries[-1] == pytest.approx(
        1e-6, rel=1e-3
    )


# Parameters ---------------------------------------------------------------------


def test_a_model_is_a_pybamm_model(built):
    assert isinstance(built, net.Model)
    assert isinstance(built, pybamm.BaseModel)
    assert built.name == "graphite particle in electrolyte"
    assert particle(name="my particle").name == "my particle"
    assert isinstance(built.definition, net.Definition)
    assert built.phases == built.definition.phases == (GRAPHITE, ELECTROLYTE)
    assert built.reactions == (ANODIC,)
    assert built.laws(GRAPHITE).laws.mixing == net.LatticeGas(LI, LATTICE)
    assert str(built.unknowns[GRAPHITE]) == "occupancy of Li, potential"
    assert built.representation == REPRESENTATION
    assert isinstance(built.default_solver, pybamm.IDAKLUSolver)
    assert built.default_var_pts == {"r": 20}


def test_parameters_are_named_from_the_definition(built):
    assert set(built.parameter_descriptions) == set(VALUES)
    # the radius is a parameter of the geometry, not of the equations
    needed = {parameter.name for parameter in built.parameters}
    assert needed | {"Graphite particle radius [m]"} == set(VALUES)


def test_parameters_of_a_reaction_state_its_equation(built):
    described = built.parameter_descriptions
    equation = "Li|graphite >> Li+|electrolyte + e-|graphite, as written"
    for name in VALUES:
        if name.startswith("Intercalation"):
            assert equation in described[name]
    assert (
        "changes sign"
        in described["Intercalation dimensionless reaction Gibbs energy [-]"]
    )
    assert "swap" in described["Intercalation charge-transfer coefficient [-]"]
    assert (
        "does not depend on the direction"
        in described["Intercalation exchange-current density [A.m-2]"]
    )
    assert built.describe_parameters().splitlines()[:2] == [
        "Reference temperature [K]",
        "    Temperature of the model",
    ]


def test_names_follow_the_names_of_the_definition():
    nmc = net.Phase("NMC", [LATTICE, LI, E])
    bath = net.Phase("bath", [SOLVENT, LI_ION, ANION])
    reaction = net.Reaction("insertion", nmc[LI] >> bath[LI_ION] + nmc[E])
    laws = net.Constitutive(
        {nmc: GRAPHITE_LAWS, bath: ELECTROLYTE_LAWS}, defaults=DEFAULTS
    )
    built = net.Model(
        geometry=net.Stack(net.PorousLayer("grains", [nmc, bath])),
        reactions=[reaction],
        constitutive=laws,
        representation=net.SingleParticle(sphere=nmc, reservoir=bath),
    )
    assert {
        "NMC lattice-gas interaction parameter [-]",
        "Maximum concentration in NMC [mol.m-3]",
        "Initial concentration in bath [mol.m-3]",
        "Bath solvation number [-]",
        "Insertion exchange-current density [A.m-2]",
        "NMC particle radius [m]",
    } <= set(built.parameter_descriptions)
    assert "NMC surface occupancy of Li" in built.variables
    values = {
        name.replace("Graphite", "NMC")
        .replace("graphite", "NMC")
        .replace("Electrolyte", "Bath")
        .replace("electrolyte", "bath")
        .replace("Intercalation", "Insertion")
        .replace("Negative particle", "NMC grains"): value
        for name, value in VALUES.items()
    }
    simulation = pybamm.Simulation(
        built, parameter_values=pybamm.ParameterValues(values)
    )
    assert simulation.solve([0, 60]).termination == "final time"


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


# What cannot be built ------------------------------------------------------------


def test_representation_is_checked():
    with pytest.raises(TypeError, match="needs Phases"):
        net.SingleParticle(sphere="particles", reservoir=ELECTROLYTE)
    with pytest.raises(ValueError, match="two different phases"):
        net.SingleParticle(sphere=ELECTROLYTE, reservoir=ELECTROLYTE)
    with pytest.raises(TypeError, match="Cannot build a model for"):
        particle(representation="a sphere")
    with pytest.raises(TypeError, match="missing 1 required positional argument"):
        net.Model(GEOMETRY, [], net.Constitutive({}))
    elsewhere = net.SingleParticle(
        sphere=net.Phase("NMC", [LATTICE, LI, E]), reservoir=ELECTROLYTE
    )
    with pytest.raises(ValueError, match="a geometry of 'NMC' and 'electrolyte' alone"):
        particle(representation=elsewhere)


def test_a_third_phase_has_no_place():
    layer = net.Phase("SEI", [LATTICE, LI_ION, E])
    laws = net.PhaseLaws(
        mixing=net.LatticeGas(LI_ION, LATTICE),
        transport=[net.TwoCarrierTransport(LI_ION, E), net.Immobile(LATTICE)],
    )
    constitutive_laws = net.Constitutive(
        {GRAPHITE: GRAPHITE_LAWS, ELECTROLYTE: ELECTROLYTE_LAWS, layer: laws},
        defaults=DEFAULTS,
    )
    covered = net.Stack(
        net.PorousLayer(
            "electrode",
            [GRAPHITE, layer, ELECTROLYTE],
            interfaces=[(GRAPHITE, ELECTROLYTE), (GRAPHITE, layer)],
        )
    )
    with pytest.raises(ValueError, match="alone, which meet; it has graphite, SEI"):
        net.Model(covered, [ANODIC], constitutive_laws, REPRESENTATION)


def test_measured_mixing_is_a_free_energy_of_mixing(solution):
    """With the open-circuit potential of the lattice gas, the law that reads
    the free energy of mixing off a curve gives the particle of the lattice
    gas; and a coefficient may be a function of the composition."""
    lattice_gas = constitutive.LatticeGas(beta=BETA)
    measured = net.PhaseLaws(
        mixing=net.MeasuredMixing(LI, LATTICE),
        transport=GRAPHITE_LAWS.transport,
    )
    model = particle(laws={GRAPHITE: measured})
    assert "Graphite lattice-gas interaction parameter [-]" not in (
        model.parameter_descriptions
    )
    values = {
        "Graphite open-circuit potential [V]": lambda y: (
            0.1 - R * T / F * lattice_gas.f(y)
        ),
        "Graphite reference diffusivity [m2.s-1]": lambda y, T: D_0 + 0 * y,
        "Intercalation exchange-current density [A.m-2]": (
            lambda c_s, c_e, T: J_0 * c_e / C_E + 0 * c_s
        ),
    }
    read_off = solve(model, values)
    for name in ("Graphite occupancy of Li", "Intercalation current density [A.m-2]"):
        np.testing.assert_allclose(
            read_off[name].entries, solution[name].entries, rtol=1e-8, atol=1e-10
        )


def test_a_reaction_may_run_one_way(solution):
    """Here the potential drives the anodic reaction. Written that way and
    let run forwards only, it starts as the one that runs both ways; written
    the other way, forwards is against the driving force and it does not
    run."""

    def forward_only(reaction, values=None):
        laws = net.ReactionLaws(kinetics=net.ForwardOnly(net.ButlerVolmer()))
        return solve(particle(reaction, laws={reaction: laws}), values)

    current = "Intercalation current density [A.m-2]"
    both_ways = solution[current].entries
    forwards = forward_only(ANODIC)[current].entries
    assert forwards[0] == pytest.approx(both_ways[0], rel=1e-9)
    assert np.all(forwards > 0)
    turned = {
        "Intercalation dimensionless reaction Gibbs energy [-]": -DELTA_G,
        "Intercalation charge-transfer coefficient [-]": 1 - ALPHA,
    }
    backwards = forward_only(CATHODIC, turned)
    assert np.abs(backwards[current].entries).max() < 1e-12 * both_ways[0]
    np.testing.assert_allclose(
        backwards["Graphite mean occupancy of Li"].entries, Y_0, rtol=1e-9
    )


def test_what_is_not_implemented_says_so():
    with pytest.raises(NotImplementedError, match="solve_for is reserved"):
        particle(solve_for={ELECTROLYTE: SOLVENT})
    at_rest = net.ReactionLaws(kinetics=net.Equilibrium())
    with pytest.raises(NotImplementedError, match=r"Equilibrium.*cannot be built yet"):
        particle(laws={ANODIC: at_rest})
    redlich_kister = net.PhaseLaws(
        mixing=net.RedlichKister(LI, LATTICE), transport=GRAPHITE_LAWS.transport
    )
    model = particle(laws={GRAPHITE: redlich_kister})
    assert "Graphite Redlich-Kister coefficient 1 [-]" in model.parameter_descriptions
    neutral = net.Reaction("exchange", GRAPHITE[LI] >> ELECTROLYTE[SOLVENT])
    with pytest.raises(NotImplementedError, match="does not move charge"):
        particle(neutral)
    corrosion = net.Reaction(
        "corrosion", GRAPHITE[LATTICE] + GRAPHITE[E] >> ELECTROLYTE[SOLVENT]
    )
    with pytest.raises(NotImplementedError, match="a species that does not move"):
        particle(corrosion)


def test_what_is_missing_is_reported_before_anything_is_built():
    with pytest.raises(net.IncompleteModelError, match="graphite: no law of mixing"):
        net.Model(
            GEOMETRY,
            [ANODIC],
            net.Constitutive({ELECTROLYTE: ELECTROLYTE_LAWS}, defaults=DEFAULTS),
            REPRESENTATION,
        )


# A definition by itself -----------------------------------------------------------


def test_a_model_prints_its_definition_and_its_representation(built):
    printed = str(built)
    assert printed.startswith(str(built.definition))
    assert (
        "graphite (lattice, Li, e-)\n  mixing: LatticeGas(guest=Li, host=lattice)"
        in printed
    )
    assert printed.endswith(
        "Representation\n\n"
        "SingleParticle: graphite is a sphere, in a reservoir of electrolyte\n\n"
        "Where the reactions take place\n\n"
        "intercalation: where graphite meets electrolyte: the surface of the sphere"
    )


def test_a_definition_can_be_used_for_a_model(solution):
    definition = net.Definition(
        GEOMETRY,
        [ANODIC],
        net.Constitutive(
            {GRAPHITE: GRAPHITE_LAWS, ELECTROLYTE: ELECTROLYTE_LAWS}, defaults=DEFAULTS
        ),
    )
    model = net.Model.from_definition(definition, REPRESENTATION)
    assert model.definition is definition
    assert model.name == "graphite particle in electrolyte"
    again = solve(model)
    np.testing.assert_array_equal(
        again["Graphite occupancy of Li"].entries,
        solution["Graphite occupancy of Li"].entries,
    )
    with pytest.raises(TypeError, match="built from a Definition"):
        net.Model.from_definition([GRAPHITE], REPRESENTATION)
