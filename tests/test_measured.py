"""Measured properties as coefficients of the laws of the theory."""

import numpy as np
import pybamm
import pytest

from pybamm_net.constitutive import (
    LatticeDiffusion,
    LatticeGas,
    MeasuredDiffusion,
    MeasuredTwoCarrierTransport,
    SolvationMixture,
    TwoCarrierTransport,
    charge_mobility,
    from_ocp,
    lattice_diffusion_is_dissipative,
    reference_diffusivity,
    two_carrier_diffusivity,
    two_carrier_is_dissipative,
)
from pybamm_net.constitutive.measured import evaluate
from pybamm_net.constitutive.thermodynamics import F

T = 298.15
Y = np.linspace(0.02, 0.98, 49)
C = np.linspace(100.0, 3000.0, 30)
C_TOT = 13000.0


def measured_diffusivity(y, T):
    return 1e-14 * (1 + 3 * y) * np.exp(-2000 * (1 / T - 1 / 298.15))


def measured_conductivity(c, T):
    return 1e-3 * c * np.exp(-c / 1500)


def measured_electrolyte_diffusivity(c, T):
    return 3e-10 * np.exp(-c / 4000)


def ocp(y):
    return 0.2 - 0.1 * y + 0.05 * np.exp(-20 * y)


def test_reference_diffusivity_gives_back_the_measured_flux():
    mixing = LatticeGas(beta=1.5)
    c_max = 30000.0
    D0 = reference_diffusivity(measured_diffusivity, mixing)
    law = LatticeDiffusion(mixing, c_max, D0(Y, T))
    measured = MeasuredDiffusion(c_max, lambda y: measured_diffusivity(y, T))
    np.testing.assert_allclose(
        law.gradient_coefficient(Y), measured.gradient_coefficient(Y), rtol=1e-13
    )


def test_reference_diffusivity_with_the_mixing_function_of_an_ocp():
    mixing = from_ocp(ocp, T)
    D0 = reference_diffusivity(measured_diffusivity, mixing)
    law = LatticeDiffusion(mixing, 1.0, D0(Y, T))
    np.testing.assert_allclose(law.diffusivity(Y), measured_diffusivity(Y, T))
    # as PyBaMM evaluates it: the function is given a symbol
    np.testing.assert_allclose(
        evaluate(D0, Y, T) * Y * (1 - Y) * mixing.Gamma(Y), measured_diffusivity(Y, T)
    )


def test_conversions_take_numbers_for_constant_properties():
    mixing = LatticeGas()
    D0 = reference_diffusivity(3e-14, mixing)
    # the ideal lattice has Gamma = 1 / (1 - y), so D0 y is the diffusivity
    np.testing.assert_allclose(D0(Y, T) * Y, 3e-14)
    assert charge_mobility(0.5)(1000.0, T) == pytest.approx(0.5 / (F * 1000.0))
    liquid = SolvationMixture(0.0)
    assert two_carrier_diffusivity(2e-10, liquid, C_TOT)(1000.0, T) == 2e-10


def test_two_carrier_conversions_give_back_the_measured_closure():
    liquid = SolvationMixture(4.0)
    measured = MeasuredTwoCarrierTransport(
        liquid,
        C_TOT,
        conductivity_function=lambda c: measured_conductivity(c, T),
        diffusivity_function=lambda c: measured_electrolyte_diffusivity(c, T),
        t_plus=0.3,
        T=T,
    )
    y = C / C_TOT
    law = TwoCarrierTransport(
        liquid,
        C_TOT,
        D=two_carrier_diffusivity(measured_electrolyte_diffusivity, liquid, C_TOT)(
            C, T
        ),
        lambda_=charge_mobility(measured_conductivity)(C, T),
        t_plus=0.3,
        T=T,
    )
    for coefficient in (
        "conductivity",
        "gradient_coefficient",
        "diffusion_coefficient",
    ):
        np.testing.assert_allclose(
            getattr(law, coefficient)(y), getattr(measured, coefficient)(y), rtol=1e-13
        )


def test_evaluate_takes_functions_of_numpy_and_of_pybamm():
    np.testing.assert_allclose(evaluate(lambda y: np.exp(y), Y), np.exp(Y))
    np.testing.assert_allclose(evaluate(lambda y: pybamm.exp(y), Y), np.exp(Y))
    np.testing.assert_allclose(evaluate(lambda y, T: y * T, Y, 2.0), 2 * Y)
    np.testing.assert_allclose(evaluate(1.5, Y), 1.5)
    assert evaluate(lambda y: 2 * y, 0.25).shape == (1,)


def test_lattice_diffusion_is_dissipative_with_a_positive_mobility():
    mixing = from_ocp(ocp, T)
    D0 = reference_diffusivity(measured_diffusivity, mixing)
    assert lattice_diffusion_is_dissipative(D0, mixing, Y, T)
    assert lattice_diffusion_is_dissipative(1e-14, LatticeGas(), Y, T)
    assert not lattice_diffusion_is_dissipative(-1e-14, LatticeGas(), Y, T)
    assert not lattice_diffusion_is_dissipative(lambda y, T: y - 0.5, LatticeGas(), Y)


def test_an_ocp_that_rises_is_not_a_stable_phase():
    """Where the potential rises with the occupancy the thermodynamic factor
    is negative. A measured diffusivity is positive there all the same, so the
    mobility it implies is negative."""

    def bump(y):
        return 0.2 - 0.1 * y + 0.02 * np.exp(-(((y - 0.5) / 0.05) ** 2))

    mixing = from_ocp(bump, T)
    assert np.asarray(mixing.Gamma(Y)).min() < 0
    D0 = reference_diffusivity(measured_diffusivity, mixing)
    assert not lattice_diffusion_is_dissipative(D0, mixing, Y, T)
    stable = Y[Y > 0.7]
    assert lattice_diffusion_is_dissipative(D0, mixing, stable, T)


def test_two_carrier_is_dissipative_with_positive_coefficients():
    liquid = SolvationMixture(4.0)
    D = two_carrier_diffusivity(measured_electrolyte_diffusivity, liquid, C_TOT)
    lambda_ = charge_mobility(measured_conductivity)
    assert two_carrier_is_dissipative(D, lambda_, 0.3, C, T)
    assert two_carrier_is_dissipative(1e-10, 1e-8, 0.3, C, T)
    assert not two_carrier_is_dissipative(-1e-10, 1e-8, 0.3, C, T)
    assert not two_carrier_is_dissipative(D, lambda c, T: 1e-8 * (c - 1000), 0.3, C, T)


def test_charge_mobility_is_that_of_the_theory():
    """sigma = c Lambda with Lambda = F lambda."""
    lambda_ = 9.8e-9
    conductivity = charge_mobility(lambda c, T: F * lambda_ * c)
    np.testing.assert_allclose(conductivity(C, T), lambda_)
