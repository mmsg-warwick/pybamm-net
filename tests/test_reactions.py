import numpy as np
import pybamm
import pytest

from homogenised_sei.constitutive import LatticeGas, SolvationMixture, from_ocp
from homogenised_sei.constitutive.thermodynamics import F, R
from homogenised_sei.reactions import (
    Reaction,
    butler_volmer,
    gibbs_energy_from_ocp,
    overpotential,
)
from homogenised_sei.reactions.sei2 import (
    INTERCALATION,
    ION_TRANSFER,
    SEI_INTERCALATION,
)
from homogenised_sei.species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE, SEI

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


def test_reaction_accepts_lists():
    reaction = Reaction(
        "r", [ELECTROLYTE], [ACTIVE_MATERIAL], [ACTIVE_MATERIAL, ELECTROLYTE]
    )
    assert reaction == Reaction(
        "r", (ELECTROLYTE,), (ACTIVE_MATERIAL,), (ACTIVE_MATERIAL, ELECTROLYTE)
    )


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
