"""A cell with a layer on its negative particles, built from its definition:
against the cell assembled by hand, against the paper code (full_system_sei)
and against the figures of the paper.

The reference solutions of the paper code are stored in tests/data, written by
tests/data/generate_full_system_sei_reference.py.
"""

from pathlib import Path

import numpy as np
import pybamm
import pytest
from test_build_porous_stack import (
    ANODIC,
    LAYERS,
    OLD_POINTS,
    POINTS,
    Li,
    Li_ion,
    cell,
    constitutive,
    converted,
    e,
    electrolyte,
    graphite,
    lattice,
    negative_particle,
    nmc,
    pores,
    positive_particle,
    solvent,
    stack,
    translated,
)

import pybamm_net as net
from pybamm_net import constitutive as laws_of
from pybamm_net.assembly import FullCellWithSEI
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.parameters import chen2020_net_sei, lgm50_net
from pybamm_net.reactions import log_activities
from pybamm_net.reactions.sei2 import (
    ELECTRON_TRANSFER,
    FORMATION,
    ION_TRANSFER,
    reference_gibbs_energies,
)
from pybamm_net.species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE, SEI

DATA = Path(__file__).parent / "data"
GROWTH = np.load(DATA / "full_system_sei_growth.npz")
FIGURES = np.load(DATA / "full_system_sei_figures.npz")
T_END = 1800  # [s]
CYCLE = [
    "Discharge at 1C for 30 minutes",
    "Rest for 10 minutes",
    "Charge at C/2 for 30 minutes",
]
DAY = (
    "Discharge at C/3 for 1.5 hours",
    "Rest for 4 hours",
    "Charge at C/3 until 4.2 V",
    "Rest for 17 hours",
)

# The layer: a region, a phase with the species that it is made of, and the
# four reactions on its two faces, which take the place of intercalation
layer = net.Region("SEI")
product = net.Species("SEI product")
sei = net.Phase("SEI", layer, [product, Li_ion, e])

inner_intercalation = net.Reaction(
    "SEI intercalation", graphite[Li] >> sei[Li_ion] + graphite[e]
)
electron_transfer = net.Reaction("electron transfer", sei[e] >> graphite[e])
ion_transfer = net.Reaction("ion transfer", sei[Li_ion] >> electrolyte[Li_ion])
formation = net.Reaction(
    "formation",
    sei[product] >> electrolyte[Li_ion] + electrolyte[solvent] + sei[e],
)
REACTIONS = (
    inner_intercalation,
    electron_transfer,
    ion_transfer,
    formation,
    ANODIC[1],
)
SEI_LAWS = {
    sei: net.PhaseLaws(
        mixing=net.LatticeGas(Li_ion, product),
        transport=[net.TwoCarrierTransport(Li_ion, e), net.Immobile(product)],
    ),
    electron_transfer: net.ReactionLaws(kinetics=net.Equilibrium()),
    formation: net.ReactionLaws(kinetics=net.OneWay(net.ButlerVolmer(), "backward")),
}
MEASURED = net.PhaseLaws(
    mixing=net.OpenCircuitPotential(Li, lattice),
    transport=[net.LatticeDiffusion(Li), net.Conduction(e), net.Immobile(lattice)],
)


def with_sei(reactions=REACTIONS, laws=None, measured=True, **changes):
    """The cell with the layer; with the free energies of mixing of the active
    materials read off their open-circuit potentials, as in the paper, or with
    those of the theory."""
    laws = dict(SEI_LAWS if laws is None else laws)
    if measured:
        laws |= {graphite: MEASURED, nmc: MEASURED}
    return cell(
        reactions=reactions,
        phases=[graphite, nmc, electrolyte, sei],
        constitutive=constitutive(laws=laws),
        representation=stack(shells={layer: negative_particle}, **changes),
    )


def sei_translated(old, gibbs_energy):
    """The parameters of the layer of the cell assembled by hand, under the
    names that the definition above generates.

    ``gibbs_energy`` is that of intercalation without the layer, as the old
    cell has it: towards the particle. The old cell takes the energy of
    intercalation at the inner face from it and from that of ion transfer;
    here each reaction has its own. Three of the four reactions are written
    the other way round here, so their energies have the other sign; electron
    transfer is written as it was.
    """
    ion = old["SEI ion-transfer dimensionless reaction Gibbs energy [-]"]
    c_tot = old["Maximum SEI concentration [mol.m-3]"]
    return {
        "Maximum concentration in SEI [mol.m-3]": c_tot,
        "Initial concentration in SEI [mol.m-3]": old["Initial SEI occupancy [-]"]
        * c_tot,
        "Initial SEI thickness [m]": old["Initial SEI thickness [m]"],
        "Molar volume of SEI product in SEI [m3.mol-1]": old[
            "SEI molar volume [m3.mol-1]"
        ],
        "SEI reference diffusivity [m2.s-1]": old["SEI reference diffusivity [m2.s-1]"],
        "Charge mobility in SEI [m2.V-1.s-1]": old[
            "Charge mobility in the SEI [m2.V-1.s-1]"
        ],
        "Transference number of Li+ in SEI": old["SEI cation transference number"],
        "SEI lattice-gas interaction parameter [-]": 0.0,
        "SEI intercalation exchange-current density [A.m-2]": old[
            "Negative electrode exchange-current density [A.m-2]"
        ],
        "Ion transfer exchange-current density [A.m-2]": old[
            "SEI ion-transfer exchange-current density [A.m-2]"
        ],
        "Formation exchange-current density [A.m-2]": old[
            "SEI formation exchange-current density [A.m-2]"
        ],
        "SEI intercalation dimensionless reaction Gibbs energy [-]": -(
            gibbs_energy - ion
        ),
        "Ion transfer dimensionless reaction Gibbs energy [-]": -ion,
        "Electron transfer dimensionless reaction Gibbs energy [-]": old[
            "SEI electron-transfer dimensionless reaction Gibbs energy [-]"
        ],
        "Formation dimensionless reaction Gibbs energy [-]": -old[
            "SEI formation dimensionless reaction Gibbs energy [-]"
        ],
        "SEI intercalation charge-transfer coefficient [-]": 0.5,
        "Ion transfer charge-transfer coefficient [-]": 0.5,
        "Formation charge-transfer coefficient [-]": 0.5,
    }


def paper_values(**changes):
    """The parameter set of the paper, ``Chen2020_NET_SEI``, for the cell
    above: its measured properties as coefficients of the laws, and its layer
    under the names of the definition."""
    old = dict(chen2020_net_sei.get_parameter_values()) | changes
    new, _ = converted(old)
    without_layer = "Negative intercalation dimensionless reaction Gibbs energy [-]"
    # the exchange-current densities of this set are numbers
    positive = "Positive intercalation exchange-current density [A.m-2]"
    constant = {positive: old["Positive electrode exchange-current density [A.m-2]"]}
    return pybamm.ParameterValues(
        dict(new) | constant | sei_translated(old, -new[without_layer])
    )


def lgm50_with_sei():
    """The parameter set of the theory, ``LGM50_NET``, with the layer of the
    paper added: for the cell assembled by hand. The Gibbs energies of the
    reactions of the layer come from its initial state, as in the paper."""
    old = dict(lgm50_net.get_parameter_values())
    paper = chen2020_net_sei.get_parameter_values()
    T = old["Reference temperature [K]"]
    c_tot = old["Maximum electrolyte concentration [mol.m-3]"]
    y_e = old["Initial concentration in electrolyte [mol.m-3]"] / c_tot
    sto = (
        old["Initial concentration in negative electrode [mol.m-3]"]
        / old["Maximum concentration in negative electrode [mol.m-3]"]
    )
    particle = laws_of.RedlichKister(
        A=tuple(old[f"Negative electrode A{k} [-]"] for k in range(1, 14)),
        gamma=old["Negative enthalpy parameter [-]"],
        omega=old["Negative electrode omega [-]"],
    )
    liquid = laws_of.SolvationMixture(old["Electrolyte solvation number [-]"])
    delta_g = reference_gibbs_energies(
        old["Negative electrode dimensionless reaction Gibbs energy [-]"],
        {
            ACTIVE_MATERIAL.name: log_activities(ACTIVE_MATERIAL, particle, sto),
            ELECTROLYTE.name: log_activities(ELECTROLYTE, liquid, y_e),
            SEI.name: log_activities(SEI, laws_of.LatticeGas(), 0.5),
        },
        formation_affinity=6 * R * T / F,
        T=T,
    )
    old |= {name: value for name, value in paper.items() if "SEI" in name}
    old |= {
        f"SEI {name} dimensionless reaction Gibbs energy [-]": float(
            delta_g[reaction.name]
        )
        for name, reaction in (
            ("ion-transfer", ION_TRANSFER),
            ("electron-transfer", ELECTRON_TRANSFER),
            ("formation", FORMATION),
        )
    }
    return old


def theory_values():
    """:func:`lgm50_with_sei` for the cell above."""
    old = lgm50_with_sei()
    new = translated()
    gibbs_energy = old["Negative electrode dimensionless reaction Gibbs energy [-]"]
    return pybamm.ParameterValues(dict(new) | sei_translated(old, gibbs_energy))


def tight():
    return pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)


def solve(model, values, t_end=T_END, points=None, solver=None):
    """On a coarse mesh, unless another is given."""
    old = isinstance(model, FullCellWithSEI)
    coarse = (OLD_POINTS | {"xi_n": 10}) if old else (POINTS | {"xi_SEI": 10})
    simulation = pybamm.Simulation(
        model,
        parameter_values=pybamm.ParameterValues(values),
        var_pts=coarse if points is None else points,
        solver=solver or tight(),
    )
    return simulation.solve([0, t_end], t_interp=np.linspace(0, t_end, 7))


def steady(field, **tolerance):
    """Assert that a field along the stack keeps the values it starts with."""
    np.testing.assert_allclose(
        field, np.broadcast_to(field[..., :1], field.shape), **tolerance
    )


@pytest.fixture(scope="module")
def built():
    return with_sei()


@pytest.fixture(scope="module")
def discharge(built):
    return solve(built, paper_values())


@pytest.fixture(scope="module")
def by_hand():
    return solve(
        FullCellWithSEI(kinetics="explicit"), chen2020_net_sei.get_parameter_values()
    )


# Against the cell assembled by hand ---------------------------------------------

SAME = {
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


@pytest.mark.parametrize("name", SAME)
def test_equal_to_the_cell_assembled_by_hand(discharge, by_hand, name):
    """The cell of the paper on a 1C discharge. The agreement is that of the
    tolerance of the solver and of the conversion of the measured properties
    (step 14e, part 1). The current in the layer is a difference of
    potentials that are nearly equal, and agrees less closely."""
    expected = by_hand[SAME[name]].entries
    scale = np.abs(expected).max()
    tolerance = 1e-3 if name == "SEI current density [A.m-2]" else 1e-6
    np.testing.assert_allclose(
        discharge[name].entries, expected, rtol=tolerance, atol=tolerance * scale
    )


def test_voltage_and_growth_are_those_of_the_cell_assembled_by_hand(discharge, by_hand):
    np.testing.assert_allclose(
        discharge["Voltage [V]"].entries, by_hand["Voltage [V]"].entries, atol=1e-7
    )
    grown = discharge["SEI thickness [m]"].entries - 5e-9
    expected = by_hand["SEI thickness [m]"].entries - 5e-9
    np.testing.assert_allclose(grown, expected, atol=1e-6 * expected.max())


def tighter():
    return pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)


@pytest.fixture(scope="module")
def theory():
    """With the laws and the parameters of the theory, where no measured
    property is converted: the two cells are then apart by the tolerance of
    the solver, a hundred times tighter here than elsewhere."""
    new = solve(with_sei(measured=False), theory_values(), solver=tighter())
    old = solve(
        FullCellWithSEI(properties="specific", kinetics="explicit"),
        lgm50_with_sei(),
        solver=tighter(),
    )
    return new, old


THEORY = (
    "Voltage [V]",
    "SEI thickness [m]",
    "SEI occupancy of Li+",
    "SEI reduced potential [V]",
    "Formation current density [A.m-2]",
    "Ion transfer current density [A.m-2]",
    "Electron transfer current density [A.m-2]",
    "Electrolyte volume fraction",
    "Electrolyte concentration of Li+ [mol.m-3]",
    "Graphite occupancy of Li",
    "Total SEI product in SEI [mol]",
)


@pytest.mark.parametrize("name", THEORY)
def test_equal_to_the_cell_assembled_by_hand_with_the_laws_of_the_theory(theory, name):
    new, old = theory
    expected = old[SAME[name]].entries
    scale = np.abs(expected).max()
    np.testing.assert_allclose(
        new[name].entries, expected, rtol=1e-8, atol=1e-8 * scale
    )


# What is derived -----------------------------------------------------------------

LITHIUM = (
    "Total Li in graphite [mol]",
    "Total Li in NMC [mol]",
    "Total Li+ in electrolyte [mol]",
    "Total Li+ in SEI [mol]",
    "Total SEI product in SEI [mol]",
)


def total_lithium(solution):
    return sum(solution[name].entries for name in LITHIUM)


def test_lithium_is_conserved(discharge):
    """Each unit of the product binds one lithium: with what moves in the
    three phases and in the layer, the total stays."""
    total = total_lithium(discharge)
    np.testing.assert_allclose(total, total[0], rtol=1e-11)
    made = discharge["Total SEI product in SEI [mol]"].entries
    assert made[-1] > made[0]


def test_the_pores_lose_the_volume_that_the_layer_gains(discharge):
    electrode = slice(0, POINTS["x_negative_electrode"])
    pores_ = discharge["Electrolyte volume fraction"].entries
    layers = discharge["SEI volume fraction"].entries
    steady(pores_[electrode] + layers, rtol=1e-13)
    assert np.all(layers[:, -1] > layers[:, 0])
    # where there is no layer the pores keep their volume, and so do the
    # particles everywhere
    steady(pores_[electrode.stop :], rtol=0)
    steady(discharge["Graphite volume fraction"].entries, rtol=0)


def test_the_layer_grows_by_the_molar_volume_of_what_is_made(discharge):
    """Formation is written as the product dissolving, and runs backwards:
    each mole that it makes adds the molar volume to the layer."""
    volume = paper_values()["Molar volume of SEI product in SEI [m3.mol-1]"]
    rate = discharge["Formation rate [mol.m-2.s-1]"].entries
    assert rate.min() < 0
    # the switch is smooth: what it lets through the wrong way is negligible
    assert rate.max() < 1e-3 * -rate.min()
    np.testing.assert_allclose(
        discharge["SEI growth rate [m.s-1]"].entries, -volume * rate, rtol=1e-12
    )
    # filling the sites of the layer does not thicken it
    filled = discharge["Total Li+ in SEI [mol]"].entries
    assert np.ptp(filled) > 0.1 * filled[0]


def test_electron_transfer_stays_at_equilibrium(discharge):
    """It gives the potential of the layer on its inner face, and carries the
    current that intercalation does not: what leaves the outer face."""
    across = (
        discharge["Graphite electrostatic potential [V]"].entries
        - discharge["SEI electrostatic potential at inner face [V]"].entries
    )
    np.testing.assert_allclose(
        across, discharge["Electron transfer equilibrium potential [V]"].entries
    )
    inner = (
        discharge["SEI intercalation current density [A.m-2]"].entries
        + discharge["Electron transfer current density [A.m-2]"].entries
    )
    outer = (
        discharge["Ion transfer current density [A.m-2]"].entries
        + discharge["Formation current density [A.m-2]"].entries
    )
    radius = paper_values()["Negative particle radius [m]"]
    ratio = (1 + discharge["SEI thickness [m]"].entries / radius) ** 2
    np.testing.assert_allclose(inner, ratio * outer, rtol=1e-10)
    np.testing.assert_allclose(
        discharge["Interfacial current density [A.m-2]"].entries[
            : POINTS["x_negative_electrode"]
        ],
        inner,
        rtol=1e-12,
    )


def test_rest_starts_at_the_equilibrium_of_the_reactions_that_run_both_ways(built):
    """The initial potentials are those with electron transfer, ion transfer
    and positive intercalation at rest. Formation runs one way and gives no
    potential: in the initial state of the paper it is 6 RT/F from rest. With
    formation too slow to disturb the others, the cell starts there."""
    slow = {
        "Current function [A]": 0.0,
        "SEI formation exchange-current density [A.m-2]": 1e-30,
    }
    rest = solve(built, paper_values(**slow), t_end=60)
    for reaction in ("Ion transfer", "Positive intercalation", "SEI intercalation"):
        overpotential = rest[f"{reaction} overpotential [V]"].entries
        np.testing.assert_allclose(overpotential, 0, atol=1e-9)
    thermal = R * 298.15 / F
    np.testing.assert_allclose(
        rest["Formation overpotential [V]"].entries, -6 * thermal, atol=1e-9
    )
    steady(rest["Voltage [V]"].entries, atol=1e-9)


@pytest.fixture(scope="module")
def cycle(built):
    experiment = pybamm.Experiment(CYCLE, period="2 minutes")
    return default_mesh(built, paper_values(), experiment=experiment).solve()


def test_formation_runs_one_way(discharge, cycle):
    for solution in (discharge, cycle):
        j_form = solution["Formation current density [A.m-2]"].entries
        # the switch is smooth: what it lets through the wrong way is negligible
        assert j_form.max() < 1e-3 * -j_form.min()
        thickness = solution["X-averaged SEI thickness [m]"].entries
        assert np.all(np.diff(thickness) > -1e-6 * np.ptp(thickness))


def test_one_way_refers_to_the_equation_as_written(discharge):
    """Formation turned round and let run forwards is the same reaction."""
    turned = net.Reaction(
        "formation",
        electrolyte[Li_ion] + electrolyte[solvent] + sei[e] >> sei[product],
    )
    forward = net.ReactionLaws(kinetics=net.OneWay(net.ButlerVolmer(), "forward"))
    reactions = (*REACTIONS[:3], turned, REACTIONS[4])
    laws = {key: law for key, law in SEI_LAWS.items() if key != formation}
    gibbs = "Formation dimensionless reaction Gibbs energy [-]"
    values = paper_values()
    values[gibbs] = -values[gibbs]
    solution = solve(with_sei(reactions, laws | {turned: forward}), values)
    np.testing.assert_allclose(
        solution["SEI thickness [m]"].entries,
        discharge["SEI thickness [m]"].entries,
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        solution["Formation current density [A.m-2]"].entries,
        -discharge["Formation current density [A.m-2]"].entries,
        rtol=1e-6,
        atol=1e-12,
    )


def test_pore_closure_stops_the_solve(built):
    """The balance of the pores divides by their volume fraction, so a solve
    stops a margin before a layer fills them."""
    narrow = {"Current function [A]": 0.0, "Negative electrode porosity": 0.002}
    solution = solve(built, paper_values(**narrow), t_end=30 * 24 * 3600)
    assert solution.termination == (
        "event: Minimum electrolyte volume fraction in the negative electrode"
    )
    left = solution["Electrolyte volume fraction"].entries[:, -1].min()
    assert left == pytest.approx(1e-3, abs=1e-6)


# A layer that does not grow -----------------------------------------------------


@pytest.fixture(scope="module")
def passive():
    """A layer that lithium ions cross and nothing else: no electrons enter
    it, and nothing makes its product. No reaction stays at equilibrium on its
    inner face, so its potential there is solved for."""
    reactions = (inner_intercalation, ion_transfer, ANODIC[1])
    model = with_sei(reactions, {sei: SEI_LAWS[sei]}, measured=False)
    values = theory_values()
    # a layer that lithium ions cross easily
    values["Charge mobility in SEI [m2.V-1.s-1]"] = 1e-3 / F
    values["SEI reference diffusivity [m2.s-1]"] = 1e-12
    values["Ion transfer exchange-current density [A.m-2]"] = 1e3
    return model, solve(model, values, t_end=600)


def test_a_layer_without_formation_keeps_its_thickness(passive):
    model, solution = passive
    assert solution.termination == "final time"
    np.testing.assert_allclose(solution["SEI thickness [m]"].entries, 5e-9, rtol=1e-12)
    np.testing.assert_array_equal(solution["SEI growth rate [m.s-1]"].entries, 0)
    assert "Molar volume of SEI product in SEI [m3.mol-1]" not in (
        model.parameter_descriptions
    )
    assert not [event for event in model.events if "volume fraction" in event.name]
    steady(solution["Electrolyte volume fraction"].entries, rtol=1e-12)


def test_a_layer_without_formation_conserves_lithium_and_charge(passive):
    _, solution = passive
    total = sum(solution[name].entries for name in LITHIUM[:4])
    np.testing.assert_allclose(total, total[0], rtol=1e-11)
    # the layer stores no charge: what enters through its inner face leaves
    # through its outer one
    radius = theory_values()["Negative particle radius [m]"]
    ratio = (1 + 5e-9 / radius) ** 2
    np.testing.assert_allclose(
        solution["SEI intercalation current density [A.m-2]"].entries[:, 1:],
        ratio * solution["Ion transfer current density [A.m-2]"].entries[:, 1:],
        rtol=1e-6,
    )
    assert np.all(solution["SEI intercalation current density [A.m-2]"].entries > 0)


def test_a_thin_layer_that_conducts_well_leaves_the_cell_as_it_was(passive):
    """Against the cell without the layer. With ion transfer fast, the two
    reactions in series are intercalation: their Gibbs energies add up to
    its own."""
    _, solution = passive
    without = solve(cell(), translated(), t_end=600, points=POINTS)
    difference = solution["Voltage [V]"].entries - without["Voltage [V]"].entries
    assert 0 < np.abs(difference[1:]).max() < 1e-3


# Against the paper code ---------------------------------------------------------

OUTPUTS = {
    "voltage": "Voltage [V]",
    "thickness": "SEI thickness [m]",
    "y_inner": "SEI inner-face occupancy of Li+",
    "y_outer": "SEI outer-face occupancy of Li+",
    "j_form": "Formation current density [A.m-2]",
    "c_e": "Electrolyte concentration of Li+ [mol.m-3]",
    "sto_n": "Graphite surface occupancy of Li",
    "porosity": "Electrolyte volume fraction",
}


def differences(solution, run):
    """Largest differences from the paper code after t = 0. The paper code
    has the porosity of the negative electrode; the pores here run through
    the stack."""
    apart = {}
    for key, name in OUTPUTS.items():
        expected = GROWTH[f"{key}_{run}"]
        entries = solution[name].entries
        if key == "porosity":
            entries = entries[: expected.shape[0]]
        apart[key] = np.abs(entries - expected)[..., 1:].max()
    return apart


def default_mesh(built, values, **kwargs):
    """On the default mesh, which is that of the stored solutions."""
    return pybamm.Simulation(built, parameter_values=values, solver=tight(), **kwargs)


@pytest.fixture(scope="module")
def paper_discharge(built):
    t = GROWTH["t_discharge"]
    return default_mesh(built, paper_values()).solve([0, t[-1]], t_interp=t)


@pytest.fixture(scope="module")
def paper_storage(built):
    t = GROWTH["t_storage"]
    values = paper_values(**{"Current function [A]": 0.0})
    return default_mesh(built, values).solve([0, t[-1]], t_interp=t)


def test_discharge_matches_the_paper_code(paper_discharge):
    """A 1C discharge, to the tolerances of the cell assembled by hand
    (tests/test_full_cell_sei.py)."""
    difference = differences(paper_discharge, "discharge")
    assert difference["voltage"] < 1e-3  # [V]
    assert difference["thickness"] < 1e-15  # [m], of a growth of 8e-12
    assert difference["y_inner"] < 1e-5
    assert difference["y_outer"] < 1e-5
    assert difference["j_form"] < 1e-8  # [A.m-2], of 5e-5
    assert difference["c_e"] < 0.5  # [mol.m-3], of 1000
    assert difference["sto_n"] < 1e-4
    assert difference["porosity"] < 1e-9


def test_storage_matches_the_paper_code(paper_storage):
    """A month at rest, in which the layer grows from 5 nm to 39 nm."""
    assert paper_storage.termination == "final time"
    thickness = paper_storage["X-averaged SEI thickness [m]"].entries
    assert thickness[-1] > 7 * thickness[0]
    difference = differences(paper_storage, "storage")
    assert difference["voltage"] < 1e-8  # [V]
    assert difference["thickness"] < 1e-13  # [m], of a growth of 3.4e-8
    assert difference["y_outer"] < 1e-7
    assert difference["j_form"] < 1e-10  # [A.m-2], of 4e-4
    assert difference["c_e"] < 1e-3  # [mol.m-3]
    assert difference["porosity"] < 1e-8
    total = total_lithium(paper_storage)
    np.testing.assert_allclose(total, total[0], rtol=1e-9)


def test_lithium_bound_in_storage_matches_the_paper_code(paper_storage):
    values = paper_values()
    area = values["Electrode width [m]"] * values["Electrode height [m]"]
    bound = paper_storage["Total SEI product in SEI [mol]"].entries / area
    reference = GROWTH["bound_storage"]  # since t = 0 [mol.m-2]
    np.testing.assert_allclose(bound - bound[0], reference, atol=1e-6 * reference[-1])


def test_cycle_matches_the_paper_code(cycle):
    """Discharge, rest and charge, driven by an experiment."""
    assert cycle.termination == "final time"
    np.testing.assert_allclose(cycle["Time [s]"].entries, GROWTH["t_cycle"])
    difference = differences(cycle, "cycle")
    assert difference["voltage"] < 1e-3  # [V]
    assert difference["thickness"] < 1e-14  # [m]
    assert difference["j_form"] < 1e-7  # [A.m-2]
    assert difference["porosity"] < 1e-9


# The figures of the paper -------------------------------------------------------
#
# To the tolerances that the brief states under step 12, which are those of
# tests/test_paper_figures.py for the cell assembled by hand.


@pytest.fixture(scope="module")
def dfn_limit(built):
    """Figure 1. A 1C discharge with the layer removed by its parameters, and
    PyBaMM's DFN model on the same mesh: uniform finite volumes, 20 in each
    layer and in each particle."""
    old = chen2020_net_sei.get_parameter_values()
    eps_s = old["Negative electrode active material volume fraction"]
    radius = old["Negative particle radius [m]"]
    changes = {
        "SEI formation exchange-current density [A.m-2]": 1e-30,
        "SEI ion-transfer exchange-current density [A.m-2]": 1e3,
        "SEI reference diffusivity [m2.s-1]": 1e-12,
        "Charge mobility in the SEI [m2.V-1.s-1]": 1e-3 / F,
        "Initial SEI thickness [m]": 1e-10,
        "Negative electrode porosity": 1 - eps_s * (1 + 1e-10 / radius) ** 3,
    }
    dfn_values = pybamm.ParameterValues("Chen2020")
    for name in (
        "Negative electrode exchange-current density [A.m-2]",
        "Positive electrode exchange-current density [A.m-2]",
    ):
        dfn_values[name] = old[name]
    dfn_values["Negative electrode porosity"] = changes["Negative electrode porosity"]
    t = np.linspace(0, 3300, 331)
    ours = pybamm.Simulation(
        built,
        parameter_values=paper_values(**changes),
        var_pts=built.default_var_pts | {"x_separator": 20},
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
    ours_c = ours["Electrolyte concentration of Li+ [mol.m-3]"](t=3000, x=x)
    dfn_c = dfn["Electrolyte concentration [mol.m-3]"](t=3000, x=x)
    assert np.abs(ours_c - dfn_c).max() < 0.1


def test_figure_1_surfaces_are_those_of_the_dfn(dfn_limit):
    _, ours, dfn = dfn_limit
    for phase, name in (("Graphite", "Negative"), ("NMC", "Positive")):
        ours_mean = ours[f"{phase} surface occupancy of Li"].entries.mean(axis=0)
        dfn_mean = dfn[f"{name} particle surface stoichiometry"].entries.mean(axis=0)
        assert np.abs(ours_mean - dfn_mean)[1:].max() < 1e-4


@pytest.mark.slow
def test_figure_2_month_of_daily_use_conserves_lithium(built):
    values = paper_values()
    area = values["Electrode width [m]"] * values["Electrode height [m]"]
    month = default_mesh(
        built, values, experiment=pybamm.Experiment([DAY] * 30, period="10 minutes")
    ).solve()
    assert month.t[-1] == pytest.approx(FIGURES["month_duration"], abs=10)
    total = total_lithium(month)
    assert np.abs(total / total[0] - 1).max() < 1e-9

    def change(*names):
        amount = sum(month[name].entries for name in names) / area
        return amount[-1] - amount[0]

    def paper(key):
        return FIGURES[f"month_{key}"][1] - FIGURES[f"month_{key}"][0]

    # lithium bound over the month: 20.95 mmol/m2 in both codes
    assert change("Total SEI product in SEI [mol]") == pytest.approx(
        paper("bound"), rel=5e-4
    )
    assert change("Total Li+ in SEI [mol]") == pytest.approx(paper("mobile"), rel=2e-3)
    assert change(
        "Total Li in graphite [mol]", "Total Li in NMC [mol]"
    ) == pytest.approx(paper("negative") + paper("positive"), rel=5e-4)
    assert abs(change("Total Li+ in electrolyte [mol]")) < 1e-5
    thickness = month["X-averaged SEI thickness [m]"].entries[-1]
    assert thickness == pytest.approx(FIGURES["month_thickness"], rel=5e-4)


def test_figure_3_year_of_storage_matches_the_paper_code(built):
    t = FIGURES["t_year"]
    year = pybamm.Simulation(
        built,
        parameter_values=paper_values(**{"Current function [A]": 0.0}),
        var_pts=built.default_var_pts | {"xi_SEI": 40},
        solver=tight(),
    ).solve([0, t[-1]], t_interp=t)
    thickness = year["X-averaged SEI thickness [m]"].entries
    np.testing.assert_allclose(thickness, FIGURES["year_thickness"], atol=1e-11)
    # 136.6 nm after a year
    assert thickness[-1] == pytest.approx(136.6e-9, abs=0.05e-9)


# Parameters and what a model says of itself --------------------------------------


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
    assert set(built.parameter_descriptions) <= set(paper_values().keys())


def test_parameters_of_the_layer(built):
    described = built.parameter_descriptions
    for name in sei_translated(
        chen2020_net_sei.get_parameter_values(), gibbs_energy=0.0
    ):
        assert name in described
    volume = described["Molar volume of SEI product in SEI [m3.mol-1]"]
    assert "Volume of SEI per mole of SEI product" in volume
    assert (
        "with SEI at its initial thickness" in described["Negative electrode porosity"]
    )
    assert "with SEI" not in described["Positive electrode porosity"]
    gibbs = described["Formation dimensionless reaction Gibbs energy [-]"]
    assert "SEI product|SEI >> Li+|electrolyte + solvent|electrolyte + e-|SEI" in gibbs
    # an equilibrium has a Gibbs energy and no rate
    assert "Electron transfer dimensionless reaction Gibbs energy [-]" in described
    assert "Electron transfer exchange-current density [A.m-2]" not in described


def test_model_says_where_each_reaction_takes_place(built):
    """Deduced from the phases of the reaction and from what the
    representation puts in contact."""
    assert built.placements == {
        inner_intercalation: "on the inner face of SEI",
        electron_transfer: "on the inner face of SEI",
        ion_transfer: "on the outer face of SEI",
        formation: "on the outer face of SEI",
        ANODIC[1]: "on the surface of positive particle",
    }
    text = str(built)
    assert "Where the reactions take place" in text
    assert "formation: on the outer face of SEI" in text
    assert "positive intercalation: on the surface of positive particle" in text


def test_model_prints_its_shell(built):
    assert "SEI: a shell on negative particle" in str(built)
    assert "xi_SEI" in built.default_var_pts
    assert "negative particle SEI" in built.default_geometry


def test_mixing_laws_say_which_species_carry_volume():
    assert net.LatticeGas(Li_ion, product).carries_volume == (product,)
    assert net.OpenCircuitPotential(Li, lattice).carries_volume == (lattice,)
    assert net.RedlichKister(Li, lattice).carries_volume == (lattice,)
    anion = electrolyte.species[2]
    assert net.SolvationMixture(solvent, Li_ion, anion).carries_volume == (
        solvent,
        Li_ion,
        anion,
    )


# What is refused -----------------------------------------------------------------


def test_particles_under_a_shell_do_not_meet_the_pores():
    with pytest.raises(ValueError, match="do not meet: 'SEI' is between them"):
        with_sei((*REACTIONS, ANODIC[0]))


def test_a_reaction_needs_phases_that_are_in_contact():
    """The two electrodes are in different layers, and the layer on the
    negative particles does not reach the positive ones."""
    shuttle = net.Reaction("shuttle", graphite[Li] + nmc[e] >> nmc[Li] + graphite[e])
    with pytest.raises(ValueError, match="'graphite' and 'NMC', which do not meet"):
        with_sei((*REACTIONS, shuttle))
    with pytest.raises(ValueError, match="'graphite' and 'NMC', which do not meet"):
        cell(reactions=(*ANODIC, shuttle))
    across = net.Reaction("across", sei[e] >> nmc[e])
    with pytest.raises(ValueError, match="'SEI' and 'NMC', which do not meet"):
        with_sei((*REACTIONS, across))
    # in a bulk, or where three phases meet
    anion = electrolyte.species[2]
    bulk = net.Reaction(
        "pairing", electrolyte[Li_ion] + electrolyte[anion] >> electrolyte[solvent]
    )
    with pytest.raises(NotImplementedError, match="not between two phases"):
        with_sei((*REACTIONS, bulk))
    triple = net.Reaction(
        "triple", graphite[Li] + sei[e] >> electrolyte[Li_ion] + 2 * graphite[e]
    )
    with pytest.raises(NotImplementedError, match="'graphite', 'SEI', 'electrolyte'"):
        with_sei((*REACTIONS, triple))


def test_what_is_not_built_says_so():
    at_rest = net.ReactionLaws(kinetics=net.Equilibrium())
    # two reactions at equilibrium on the same face
    with pytest.raises(NotImplementedError, match="'SEI intercalation' at equilib"):
        with_sei(laws=SEI_LAWS | {inner_intercalation: at_rest})
    # at equilibrium on the outer face
    with pytest.raises(NotImplementedError, match="'ion transfer' at equilibrium"):
        with_sei(laws=SEI_LAWS | {ion_transfer: at_rest})
    # the product made where the layer meets the particle
    under = net.Reaction("growth from below", sei[product] >> graphite[Li])
    with pytest.raises(NotImplementedError, match="does not move charge"):
        with_sei((*REACTIONS, under))
    charged = net.Reaction(
        "growth from below", sei[product] + sei[e] >> graphite[Li] + graphite[e]
    )
    with pytest.raises(NotImplementedError, match="on the inner face of its shell"):
        with_sei((*REACTIONS, charged))
    # a lattice that a reaction uses up
    corrosion = net.Reaction("corrosion", graphite[lattice] >> sei[Li_ion])
    with pytest.raises(
        NotImplementedError, match=r"lattice\|graphite, which has no balance"
    ):
        with_sei((*REACTIONS, corrosion))
    # a shell that is not a mixed conductor on a lattice
    diffusing = net.PhaseLaws(
        mixing=net.LatticeGas(Li_ion, product),
        transport=[
            net.LatticeDiffusion(Li_ion),
            net.Conduction(e),
            net.Immobile(product),
        ],
    )
    with pytest.raises(NotImplementedError, match="in a shell, which is not TwoCarr"):
        with_sei(laws=SEI_LAWS | {sei: diffusing})


@pytest.mark.parametrize(
    ("shells", "error", "message"),
    [
        ({"SEI": negative_particle}, TypeError, "needs Regions"),
        ({layer: pores}, ValueError, "not one of the regions of spheres"),
        ({layer: "negative particle"}, ValueError, "not one of the regions of spheres"),
        ({pores: negative_particle}, ValueError, "a shell and something else"),
        (
            {positive_particle: negative_particle},
            ValueError,
            "a shell and something else",
        ),
        (
            {layer: negative_particle, net.Region("film"): negative_particle},
            ValueError,
            "more than one shell",
        ),
    ],
)
def test_shells_of_a_stack_are_checked(shells, error, message):
    with pytest.raises(error, match=message):
        stack(shells=shells)


def test_stack_says_where_its_shells_are():
    with_shell = stack(shells={layer: negative_particle})
    assert with_shell.shell_on(negative_particle) == layer
    assert with_shell.shell_on(positive_particle) is None
    assert stack().shells == {}
    assert LAYERS[0] in str(with_shell)
