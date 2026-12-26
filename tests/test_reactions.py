import numpy as np
import pybamm
import pytest

from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.reactions import butler_volmer, cathodic_gate, overpotential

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
