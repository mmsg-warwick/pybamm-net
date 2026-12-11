import numpy as np
import pybamm
import pytest

from pybamm_net.constitutive import LatticeGas, SolvationMixture, from_ocp
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.reactions import (
    Reaction,
    butler_volmer,
    cathodic_gate,
    gibbs_energy_from_ocp,
    log_activities,
    overpotential,
)
from pybamm_net.reactions.sei2 import (
    ELECTRON_TRANSFER,
    FORMATION,
    INTERCALATION,
    ION_TRANSFER,
    SEI_INTERCALATION,
)
from pybamm_net.species.sei2 import (
    ACTIVE_MATERIAL,
    ELECTROLYTE,
    ELECTRON,
    INTERCALATED_LITHIUM,
    LITHIUM_ION,
    SEI,
)

T = 298.15

# Kinetics -----------------------------------------------------------------------


def test_butler_volmer_closed_form():
    # SEI 2, Eq. (17)
    j0, eta, alpha = 2.0, 0.03, 0.3
    s = F * eta / (R * T)
    expected = j0 * (np.exp(0.7 * s) - np.exp(-0.3 * s))
    assert butler_volmer(j0, eta, T, alpha) == pytest.approx(expected)


def test_butler_volmer_is_anodic_positive():
    assert butler_volmer(2.0, 0.05, T) > 0
    assert butler_volmer(2.0, -0.05, T) < 0
    assert butler_volmer(2.0, 0.0, T) == 0


def test_symmetric_butler_volmer_is_a_sinh():
    eta = np.linspace(-0.3, 0.3, 13)
    np.testing.assert_allclose(
        butler_volmer(2.0, eta, T), 4.0 * np.sinh(F * eta / (2 * R * T))
    )


def test_overpotential_inverts_symmetric_butler_volmer():
    eta = np.linspace(-0.5, 0.5, 21)
    j = butler_volmer(2.0, eta, T)
    np.testing.assert_allclose(overpotential(j, 2.0, T), eta, atol=1e-13)
    assert overpotential(0.0, 2.0, T) == 0


def test_kinetics_accept_symbols():
    eta = pybamm.StateVector(slice(0, 3))
    values = np.array([-0.1, 0.0, 0.1])
    j = butler_volmer(2.0, eta, T)
    np.testing.assert_allclose(
        j.evaluate(y=values.reshape(-1, 1)).ravel(), butler_volmer(2.0, values, T)
    )
    back = overpotential(j, 2.0, T)
    np.testing.assert_allclose(
        back.evaluate(y=values.reshape(-1, 1)).ravel(), values, atol=1e-14
    )


# Reactions ----------------------------------------------------------------------


def test_intercalation_mixing_term_is_table_2():
    # Theta = f_e - f_s, the SEI-free sum of "int" and "ion"
    f = {"active material": 0.7, "electrolyte": -1.4}
    assert INTERCALATION.mixing_term(f) == pytest.approx(-2.1)


def test_equilibrium_potential():
    # Eq. (18): U = (R T / F) (-delta_g + Theta)
    f = {"active material": 0.7, "electrolyte": -1.4}
    U = INTERCALATION.equilibrium_potential(-7.0, f, T)
    assert pytest.approx(R * T / F * (7.0 - 2.1)) == U


def test_overpotential_uses_the_driving_potentials():
    phi = {"active material": 0.3, "electrolyte": -0.1}
    assert INTERCALATION.overpotential(phi, 0.25) == pytest.approx(0.15)


def test_anodic_current_moves_lithium_into_the_electrolyte():
    j = 2.0  # anodic
    # Eq. (19): N_s.n = j / F out of the particle ...
    assert INTERCALATION.outward_flux(ACTIVE_MATERIAL, j) == pytest.approx(j / F)
    # ... and the same lithium arrives in the electrolyte
    assert INTERCALATION.outward_flux(ELECTROLYTE, j) == pytest.approx(-j / F)
    # the current flows from the solid to the electrolyte
    assert INTERCALATION.outward_current(ACTIVE_MATERIAL, j) == j
    assert INTERCALATION.outward_current(ELECTROLYTE, j) == -j


def test_potential_across_gives_zero_overpotential():
    U = 0.25
    phi_e = INTERCALATION.potential_across(ACTIVE_MATERIAL, 0.0, U)
    phi_s = INTERCALATION.potential_across(ELECTROLYTE, phi_e, U)
    assert phi_e == pytest.approx(-0.25)
    assert phi_s == pytest.approx(0.0)
    phi = {"active material": 0.0, "electrolyte": phi_e}
    assert INTERCALATION.overpotential(phi, U) == pytest.approx(0)


def test_reaction_rejects_phases_it_does_not_involve():
    with pytest.raises(ValueError, match="does not exchange with 'SEI'"):
        INTERCALATION.outward_flux(SEI, 1.0)
    with pytest.raises(ValueError, match="is not driven by phase 'SEI'"):
        INTERCALATION.outward_current(SEI, 1.0)
    with pytest.raises(ValueError, match="is not driven by phase 'SEI'"):
        INTERCALATION.potential_across(SEI, 0.0, 1.0)


def test_stoichiometry_and_sides_are_the_same_reaction():
    stoichiometry = {
        (LITHIUM_ION, ELECTROLYTE): -1,
        (ELECTRON, ACTIVE_MATERIAL): -1,
        (INTERCALATED_LITHIUM, ACTIVE_MATERIAL): +1,
    }
    reaction = Reaction(
        "intercalation", stoichiometry, current=[ACTIVE_MATERIAL, ELECTROLYTE]
    )
    assert reaction == INTERCALATION
    assert reaction.phases == (ELECTROLYTE, ACTIVE_MATERIAL)
    assert hash(reaction) == hash(INTERCALATION)


def test_declarations_are_checked():
    lithium = (INTERCALATED_LITHIUM, ACTIVE_MATERIAL)
    ion = (LITHIUM_ION, ELECTROLYTE)
    electron = (ELECTRON, ACTIVE_MATERIAL)
    pair = (ACTIVE_MATERIAL, ELECTROLYTE)
    with pytest.raises(ValueError, match="does not conserve charge"):
        Reaction.from_sides("r", [ion], [lithium], pair)
    with pytest.raises(ValueError, match="is not a species of phase"):
        Reaction.from_sides("r", [ion, (ELECTRON, ELECTROLYTE)], [lithium], pair)
    with pytest.raises(ValueError, match="does not move charge between"):
        Reaction.from_sides("r", [ion, electron], [lithium], (ACTIVE_MATERIAL, SEI))
    with pytest.raises(ValueError, match="twice"):
        Reaction.from_sides("r", [ion, electron], [lithium, electron], pair)
    with pytest.raises(ValueError, match="two different phases"):
        Reaction.from_sides("r", [ion, electron], [lithium], (SEI, SEI))


@pytest.mark.parametrize(
    "reaction",
    [INTERCALATION, SEI_INTERCALATION, ELECTRON_TRANSFER, ION_TRANSFER, FORMATION],
)
def test_direction_of_writing_does_not_matter(reaction):
    """Written the other way round, with the Gibbs energy of that direction, a
    reaction has the same equilibrium potential and the same fluxes."""
    backwards = Reaction(
        "backwards",
        tuple((species, phase, -nu) for species, phase, nu in reaction.stoichiometry),
        reaction.current,
    )
    assert backwards.charge_number == -reaction.charge_number
    f = {ACTIVE_MATERIAL.name: -1.3, ELECTROLYTE.name: -2.6, SEI.name: 0.4}
    delta_g, j = 1.7, 2.0
    assert backwards.equilibrium_potential(-delta_g, f, T) == pytest.approx(
        reaction.equilibrium_potential(delta_g, f, T)
    )
    for phase in reaction.phases:
        try:
            flux = reaction.outward_flux(phase, j)
        except ValueError:
            continue
        assert backwards.outward_flux(phase, j) == pytest.approx(flux)


def test_log_activities_of_a_phase():
    y = 0.07
    liquid = SolvationMixture(4.0)
    terms = log_activities(ELECTROLYTE, liquid, y)
    # the ion and the anion share the occupancy; the solvent is declared
    assert terms == {
        "Li+": liquid.f(y),
        "anion": liquid.f(y),
        "solvent": pytest.approx(np.log(1 - 2 * y)),
    }
    # nothing is declared for the electrons or the lattice of an active material
    solid = LatticeGas(1.2)
    assert log_activities(ACTIVE_MATERIAL, solid, 0.3) == {
        "lattice": 0.0,
        "e-": 0.0,
        "Li": solid.f(0.3),
    }
    # in the SEI the ion and the electron both have its mixing function
    layer = LatticeGas()
    assert log_activities(SEI, layer, 0.5) == {
        "SEI product": 0.0,
        "Li+": layer.f(0.5),
        "e-": layer.f(0.5),
    }


def test_log_activities_accept_symbols():
    y = pybamm.Variable("y")
    terms = log_activities(ELECTROLYTE, SolvationMixture(4.0), y)
    assert all(isinstance(term, pybamm.Symbol) for term in terms.values())


def test_gibbs_energy_from_ocp_recovers_the_open_circuit_potential():
    """An open-circuit potential made from a Gibbs energy and two mixing
    functions gives them back: the equilibrium potential is the measured one in
    the reference electrolyte, and moves with the electrolyte elsewhere."""
    solid, liquid = LatticeGas(1.2), SolvationMixture(4.0)
    delta_g, y_e_ref = -7.0, 0.06

    def U(y):
        return R * T / F * (-delta_g + liquid.f(y_e_ref) - solid.f(y))

    mixing = from_ocp(U, T)
    delta_g_ocp = gibbs_energy_from_ocp(mixing.U_ref, liquid.f(y_e_ref), T)
    assert delta_g_ocp == pytest.approx(delta_g)  # the lattice gas has f(1/2) = 0

    y = np.linspace(0.05, 0.95, 7)
    for y_e in (y_e_ref, 0.02):
        f = {ACTIVE_MATERIAL.name: mixing.f(y), ELECTROLYTE.name: liquid.f(y_e)}
        np.testing.assert_allclose(
            INTERCALATION.equilibrium_potential(delta_g_ocp, f, T),
            U(y) + R * T / F * (liquid.f(y_e) - liquid.f(y_e_ref)),
            rtol=1e-12,
        )


# The reactions at the two faces of the SEI ---------------------------------------


def test_sei_reactions_have_the_equilibrium_potentials_of_the_paper():
    """full_system_sei, eq:equilibrium, with f_s = -F U_ocp / (R T)."""
    f = {ACTIVE_MATERIAL.name: -1.3, ELECTROLYTE.name: -2.6, SEI.name: 0.4}
    dg_int, dg_ion = 0.7, -3.0
    assert SEI_INTERCALATION.equilibrium_potential(dg_int, f, T) == pytest.approx(
        R * T / F * (-dg_int + f[SEI.name] - f[ACTIVE_MATERIAL.name])
    )
    assert ION_TRANSFER.equilibrium_potential(dg_ion, f, T) == pytest.approx(
        R * T / F * (-dg_ion + f[ELECTROLYTE.name] - f[SEI.name])
    )


def test_sei_reactions_in_series_are_intercalation_without_sei():
    """Across the two faces the SEI cancels: the potentials add up to that of
    intercalation from the electrolyte, with the Gibbs energies added."""
    f = {ACTIVE_MATERIAL.name: -1.3, ELECTROLYTE.name: -2.6, SEI.name: 0.4}
    dg_int, dg_ion = 0.7, -3.0
    in_series = SEI_INTERCALATION.equilibrium_potential(
        dg_int, f, T
    ) + ION_TRANSFER.equilibrium_potential(dg_ion, f, T)
    assert in_series == pytest.approx(
        INTERCALATION.equilibrium_potential(dg_int + dg_ion, f, T)
    )


def test_sei_reactions_move_lithium_through_the_layer():
    """An anodic current takes lithium out of the particle, into the SEI at its
    inner face, and out of the SEI into the electrolyte at its outer face."""
    j = 2.0
    assert SEI_INTERCALATION.outward_flux(ACTIVE_MATERIAL, j) == pytest.approx(j / F)
    assert SEI_INTERCALATION.outward_flux(SEI, j) == pytest.approx(-j / F)
    assert ION_TRANSFER.outward_flux(SEI, j) == pytest.approx(j / F)
    assert ION_TRANSFER.outward_flux(ELECTROLYTE, j) == pytest.approx(-j / F)
    assert SEI_INTERCALATION.outward_current(ACTIVE_MATERIAL, j) == j
    assert ION_TRANSFER.outward_current(ELECTROLYTE, j) == -j


def sei_terms(y_s=0.8, y_e=0.07, y_sei=0.4):
    """The species of the three phases around an SEI, with a lattice-gas
    particle."""
    return {
        ACTIVE_MATERIAL.name: log_activities(ACTIVE_MATERIAL, LatticeGas(1.2), y_s),
        ELECTROLYTE.name: log_activities(ELECTROLYTE, SolvationMixture(4.0), y_e),
        SEI.name: log_activities(SEI, LatticeGas(), y_sei),
    }


def test_electron_transfer_fixes_the_potential_of_the_layer():
    """full_system_sei, eq:sei_potential:
    phi_SEI = phi_s - (R T / F) (delta_g_elec - f_SEI), and nothing of the
    particle's lithium enters."""
    dg_elec, phi_s, y_sei = 9.0, 0.1, 0.4
    f_sei = LatticeGas().f(y_sei)
    for y_s in (0.2, 0.8):
        U = ELECTRON_TRANSFER.equilibrium_potential(dg_elec, sei_terms(y_s), T)
        assert pytest.approx(R * T / F * (dg_elec - f_sei)) == U
        phi_sei = ELECTRON_TRANSFER.potential_across(ACTIVE_MATERIAL, phi_s, U)
        assert phi_sei == pytest.approx(phi_s - R * T / F * (dg_elec - f_sei))


def test_formation_has_the_activity_of_the_free_solvent():
    """full_system_sei, eq:equilibrium:
    U_form = (R T / F) (-delta_g_form + f_e + ln(1 - 2 y_e) + f_SEI)."""
    dg_form, y_e, y_sei = -4.0, 0.07, 0.4
    U = FORMATION.equilibrium_potential(dg_form, sei_terms(y_e=y_e, y_sei=y_sei), T)
    expected = (
        -dg_form
        + SolvationMixture(4.0).f(y_e)
        + np.log(1 - 2 * y_e)
        + LatticeGas().f(y_sei)
    )
    assert pytest.approx(R * T / F * expected) == U
    # without the species of the electrolyte the solvent cannot be counted
    by_phase = {ELECTROLYTE.name: SolvationMixture(4.0).f(y_e), SEI.name: 0.0}
    assert FORMATION.mixing_term(by_phase) != pytest.approx(expected + dg_form)


def test_formation_takes_lithium_from_the_electrolyte_and_none_from_the_layer():
    j = -2.0  # the layer grows on a cathodic current
    assert FORMATION.outward_flux(ELECTROLYTE, j) == pytest.approx(-j / F)
    assert FORMATION.outward_current(SEI, j) == j
    with pytest.raises(ValueError, match="does not exchange with 'SEI'"):
        FORMATION.outward_flux(SEI, j)


def test_outer_reactions_balance_where_the_paper_says():
    """full_system_sei, eq:eta_int: ion transfer and formation are at
    equilibrium together when
    2 f_SEI = delta_g_form - delta_g_ion - ln(1 - 2 y_e)."""
    dg_ion, dg_form, y_e = -3.0, -4.0, 0.07
    two_f = dg_form - dg_ion - np.log(1 - 2 * y_e)
    y_eq = 1 / (1 + np.exp(-two_f / 2))  # the lattice gas inverted
    terms = sei_terms(y_e=y_e, y_sei=y_eq)
    assert FORMATION.equilibrium_potential(dg_form, terms, T) == pytest.approx(
        ION_TRANSFER.equilibrium_potential(dg_ion, terms, T)
    )


# One-sided kinetics -------------------------------------------------------------


def test_cathodic_gate_makes_a_reaction_one_sided():
    eta = np.array([-0.2, -0.01, 0.0, 0.01, 0.2])
    gate = cathodic_gate(eta, T)
    np.testing.assert_allclose(gate, [1, 1, 0.5, 0, 0], atol=1e-12)
    j = butler_volmer(1.5, eta, T) * gate
    assert j[2] == 0  # still exactly at equilibrium
    np.testing.assert_allclose(j[:2], butler_volmer(1.5, eta[:2], T), rtol=1e-12)
    np.testing.assert_allclose(j[3:], 0, atol=1e-12)
    assert np.all(j <= 0)


def test_cathodic_gate_width_and_symbols():
    width = 2 * R * T / (100.0 * F)
    assert cathodic_gate(width, T) == pytest.approx((1 - np.tanh(1)) / 2)
    assert cathodic_gate(width / 10, T, sharpness=10.0) == pytest.approx(
        (1 - np.tanh(0.01)) / 2
    )
    assert isinstance(cathodic_gate(pybamm.Variable("eta"), T), pybamm.Symbol)


# A chemical potential that is not the mixing function ----------------------------


def test_log_activities_take_a_chemical_potential():
    solid, y = LatticeGas(-4.5), 0.3
    terms = log_activities(ACTIVE_MATERIAL, solid, y, chemical_potential=0.123)
    # only the species that share the occupancy have it
    assert terms == {"lattice": 0.0, "e-": 0.0, "Li": 0.123}
    # what the mixing function declares is still taken at the occupancy
    liquid = SolvationMixture(4.0)
    terms = log_activities(ELECTROLYTE, liquid, 0.07, chemical_potential=0.5)
    assert terms == {
        "Li+": 0.5,
        "anion": 0.5,
        "solvent": pytest.approx(np.log(1 - 0.14)),
    }


def test_chemical_potential_without_gradient_energy_changes_nothing():
    # with l = 0 the chemical potential is f(y), and the reaction is the same
    solid, liquid = LatticeGas(-4.5), SolvationMixture(4.0)
    y_s, y_e, delta_g = 0.3, 0.07, -150.0
    present = INTERCALATION.equilibrium_potential(
        delta_g,
        {
            ACTIVE_MATERIAL.name: log_activities(ACTIVE_MATERIAL, solid, y_s),
            ELECTROLYTE.name: log_activities(ELECTROLYTE, liquid, y_e),
        },
        T,
    )
    new = INTERCALATION.equilibrium_potential(
        delta_g,
        {
            ACTIVE_MATERIAL.name: log_activities(
                ACTIVE_MATERIAL, solid, y_s, chemical_potential=solid.f(y_s)
            ),
            ELECTROLYTE.name: log_activities(ELECTROLYTE, liquid, y_e),
        },
        T,
    )
    assert new == present


def test_equilibrium_potential_follows_the_surface_chemical_potential():
    # a unit of R T in mu lowers the equilibrium potential by R T / F
    solid, liquid = LatticeGas(-4.5), SolvationMixture(4.0)

    def potential(mu):
        f = {
            ACTIVE_MATERIAL.name: log_activities(
                ACTIVE_MATERIAL, solid, 0.3, chemical_potential=mu
            ),
            ELECTROLYTE.name: log_activities(ELECTROLYTE, liquid, 0.07),
        }
        return INTERCALATION.equilibrium_potential(-150.0, f, T)

    assert potential(1.0) - potential(0.0) == pytest.approx(-R * T / F)
    assert isinstance(potential(pybamm.Variable("mu")), pybamm.Symbol)
