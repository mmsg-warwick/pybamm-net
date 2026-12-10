import numpy as np
import pybamm
import pytest

from homogenised_sei.constitutive import (
    LatticeDiffusion,
    LatticeGas,
    MeasuredDiffusion,
    MeasuredTwoCarrierTransport,
    OnsagerCoefficients,
    SolvationMixture,
    TwoCarrierTransport,
    bound_events,
    occupancy,
    ohmic_current,
)
from homogenised_sei.constitutive.thermodynamics import F, R
from homogenised_sei.geometry import Domain
from homogenised_sei.species import Balance
from homogenised_sei.species.sei2 import ELECTROLYTE

T = 298.15


def electrolyte(**kwargs):
    """The electrolyte of the fitted NET parameter set."""
    defaults = {
        "mixing": SolvationMixture(kappa=4.0),
        "c_tot": 16910.0,
        "D": 1.15e-10,
        "lambda_": 9.833e-9,
        "t_plus": 0.2594,
        "T": T,
    }
    return TwoCarrierTransport(**(defaults | kwargs))


# The constraint of Eq. (10) -----------------------------------------------------

rng = np.random.default_rng(0)
PARAMETER_SETS = [
    {"D": D, "lambda_": lam, "t_plus": t, "T": temperature}
    for D, lam, t, temperature in zip(
        10 ** rng.uniform(-13, -8, 20),
        10 ** rng.uniform(-10, -6, 20),
        rng.uniform(-0.5, 1.5, 20),
        rng.uniform(250, 350, 20),
        strict=True,
    )
]


@pytest.mark.parametrize("parameters", PARAMETER_SETS)
def test_constraint_holds_for_any_parameter_set(parameters):
    # Eq. (10): (R T / F) (2 t - 1) = S / Lambda
    closure = electrolyte(**parameters)
    lhs = R * closure.T / F * (2 * closure.t_plus - 1)
    assert closure.coupling / closure.molar_conductivity == pytest.approx(lhs)
    # ... and the Onsager coefficients behind the parameters satisfy it too
    onsager = closure.onsager
    assert onsager.coupling / onsager.molar_conductivity(closure.T) == pytest.approx(
        lhs
    )


@pytest.mark.parametrize("seed", range(10))
def test_constraint_is_an_identity_of_the_onsager_coefficients(seed):
    D11, D22 = 10 ** np.random.default_rng(seed).uniform(-12, -8, 2)
    D12 = 0.5 * np.sqrt(D11 * D22)
    onsager = OnsagerCoefficients(D11, D22, D12)
    assert onsager.coupling / onsager.molar_conductivity(T) == pytest.approx(
        R * T / F * (2 * onsager.transference_number - 1)
    )


@pytest.mark.parametrize("parameters", PARAMETER_SETS)
def test_onsager_round_trip(parameters):
    closure = electrolyte(**parameters)
    onsager = closure.onsager
    assert onsager.chemical_diffusivity == pytest.approx(closure.D)
    assert onsager.transference_number == pytest.approx(closure.t_plus)
    assert onsager.molar_conductivity(closure.T) == pytest.approx(
        closure.molar_conductivity
    )


def test_onsager_definitions():
    # SEI 2, Eq. (9)
    onsager = OnsagerCoefficients(D11=3e-10, D22=5e-10, D12=1e-10)
    assert onsager.molar_conductivity(T) == pytest.approx(F**2 / (R * T) * 6e-10)
    assert onsager.transference_number == pytest.approx(2e-10 / 6e-10)
    assert onsager.chemical_diffusivity == pytest.approx(2 * 14e-20 / 6e-10)
    assert onsager.coupling == pytest.approx(-2e-10 * F)


def test_second_law():
    assert electrolyte().is_dissipative
    assert all(electrolyte(**p).is_dissipative for p in PARAMETER_SETS)
    assert not electrolyte(D=-1e-10).is_dissipative
    assert not electrolyte(lambda_=-1e-9).is_dissipative
    assert not OnsagerCoefficients(1e-10, 1e-10, 2e-10).is_dissipative


def test_ideal_conductor_has_no_cross_coefficient():
    # D12 = 0 when D = 2 t (1 - t) Lambda R T / F^2 (the ideal mixed conductor)
    closure = electrolyte()
    ideal = 2 * 0.2594 * (1 - 0.2594) * R * T / F**2 * closure.molar_conductivity
    cross = electrolyte(D=ideal).onsager.D12
    assert cross == pytest.approx(0, abs=1e-20)


# Closed forms -------------------------------------------------------------------


def test_two_carrier_coefficients():
    closure = electrolyte()
    y = 0.06
    Gamma = 1 + 2 * 4.0 * y / (1 - 2 * y)
    assert closure.molar_conductivity == pytest.approx(F * 9.833e-9)
    assert closure.conductivity(y) == pytest.approx(16910.0 * y * F * 9.833e-9)
    assert closure.gradient_coefficient(y) == pytest.approx(1.15e-10 * 16910 * Gamma)
    assert closure.conductivity(y, 0.3) == pytest.approx(0.3 * closure.conductivity(y))
    assert closure.gradient_coefficient(y, 0.3) == pytest.approx(
        0.3 * closure.gradient_coefficient(y)
    )
    assert closure.drift(10.0) == pytest.approx(0.2594 * 10 / F)


def test_two_carrier_current_expression():
    closure = electrolyte()
    domain = Domain("separator")
    y = pybamm.Variable("y", domain=domain.name)
    phi = pybamm.Variable("phi", domain=domain.name)
    Gamma = closure.mixing.Gamma(y)
    expected = -(0.3 * closure.coupling * 16910.0 * Gamma) * pybamm.grad(y) - (
        0.3 * 16910.0 * y * closure.molar_conductivity
    ) * pybamm.grad(phi)
    assert closure.current(y, phi, 0.3) == expected


def test_lattice_diffusion():
    closure = LatticeDiffusion(LatticeGas(beta=1.5), c_max=3e4, D0=1e-14)
    y = 0.2
    # y (1 - y) Gamma = y + 2 beta y^2 (1 - y)
    assert closure.diffusivity(y) == pytest.approx(1e-14 * (0.2 + 3 * 0.04 * 0.8))
    assert closure.gradient_coefficient(y) == pytest.approx(
        3e4 * closure.diffusivity(y)
    )
    # an ideal lattice has D = D0 y, so it vanishes only when empty
    assert LatticeDiffusion(LatticeGas(), 3e4, 1e-14).diffusivity(
        0.999
    ) == pytest.approx(0.999e-14)


def test_ohmic_current():
    phi = pybamm.Variable("phi", domain="negative electrode")
    assert ohmic_current(215.0, phi, 0.5) == -(0.5 * 215.0) * pybamm.grad(phi)


# Concentration polarisation ------------------------------------------------------


def measured_electrolyte(specific):
    """The measured closure whose property functions are those of a specific
    one."""
    mixing, c_tot = specific.mixing, specific.c_tot
    return MeasuredTwoCarrierTransport(
        mixing,
        c_tot,
        conductivity_function=lambda c: F * specific.lambda_ * c,
        diffusivity_function=lambda c: specific.D * mixing.Gamma(c / c_tot),
        t_plus=specific.t_plus,
        T=specific.T,
    )


@pytest.mark.parametrize("efficiency", [1.0, 0.3])
def test_measured_two_carrier_reduces_to_the_specific_closure(efficiency):
    specific = electrolyte()
    measured = measured_electrolyte(specific)
    y = np.linspace(0.01, 0.4, 9)
    for name in ("conductivity", "gradient_coefficient", "diffusion_coefficient"):
        np.testing.assert_allclose(
            getattr(measured, name)(y, efficiency),
            getattr(specific, name)(y, efficiency),
            rtol=1e-13,
        )
    assert measured.drift(3.0) == pytest.approx(specific.drift(3.0))


def test_measured_two_carrier_coefficients():
    mixing = SolvationMixture(4.0)
    closure = MeasuredTwoCarrierTransport(
        mixing,
        c_tot=1e4,
        conductivity_function=lambda c: 1e-3 * c,
        diffusivity_function=lambda c: 2e-10 + 1e-14 * c,
        t_plus=0.3,
        T=T,
    )
    y = 0.1
    assert closure.conductivity(y, 0.5) == pytest.approx(0.5)
    assert closure.gradient_coefficient(y, 0.5) == pytest.approx(0.5 * 2.1e-10 * 1e4)
    expected = R * T / F * (2 * 0.3 - 1) * mixing.Gamma(y) * 0.5 / y
    assert closure.diffusion_coefficient(y, 0.5) == pytest.approx(expected)


def test_measured_two_carrier_current_expression():
    domain = Domain("slab", "x")
    y, phi = domain.variable("y"), domain.variable("phi")
    closure = measured_electrolyte(electrolyte())
    expected = -closure.diffusion_coefficient(y) * pybamm.grad(
        y
    ) - closure.conductivity(y) * pybamm.grad(phi)
    assert closure.current(y, phi) == expected
    assert closure.diffusion_current(y) == -closure.diffusion_coefficient(
        y
    ) * pybamm.grad(y)


def test_measured_diffusion():
    diffusion = MeasuredDiffusion(3e4, lambda y: 1e-14 * (1 + y))
    y = np.array([0.2, 0.6])
    np.testing.assert_allclose(diffusion.diffusivity(y), 1e-14 * (1 + y))
    np.testing.assert_allclose(diffusion.gradient_coefficient(y), 3e-10 * (1 + y))
    # the lattice closure is the measured one with D = D0 y (1 - y) Gamma
    lattice = LatticeDiffusion(LatticeGas(1.5), 3e4, 1e-14)
    same = MeasuredDiffusion(3e4, lattice.diffusivity)
    np.testing.assert_allclose(
        same.gradient_coefficient(y), lattice.gradient_coefficient(y)
    )


# Concentration polarisation ------------------------------------------------------

L = 1e-4  # [m]
I_APP = 20.0  # [A.m-2], along x
Y_0 = 0.06


def polarisation_cell(closure, efficiency=1.0, n_points=40):
    """Electrolyte between two lithium-ion sources: cations enter on the left
    and leave on the right at the rate i / F, anions stay."""
    domain = Domain("separator")
    y = occupancy("y", closure.mixing, domain)
    phi = pybamm.Variable("phi", domain=domain.name)
    current = closure.current(y, phi, efficiency)
    cations = I_APP / F  # along x
    balance = Balance(
        ELECTROLYTE,
        domain,
        y,
        closure.gradient_coefficient(y, efficiency),
        site_concentration=closure.c_tot,
        drift=closure.drift(current),
        boundary_fluxes={"left": -cations, "right": cations},
        boundary_drifts={
            "left": -closure.drift(I_APP),
            "right": closure.drift(I_APP),
        },
    )

    model = pybamm.BaseModel()
    model.rhs = {y: balance.rhs}
    model.algebraic = {phi: pybamm.div(current)}
    # i = I_APP on the right fixes the gradient of phi there; phi = 0 on the left
    diffusion = efficiency * closure.coupling * closure.c_tot * closure.mixing.Gamma(y)
    dy_dx = balance.boundary_conditions["right"][0]
    dphi_dx = -(I_APP + pybamm.BoundaryValue(diffusion, "right") * dy_dx) / (
        pybamm.BoundaryValue(closure.conductivity(y, efficiency), "right")
    )
    model.boundary_conditions = {
        y: balance.boundary_conditions,
        phi: {"left": (pybamm.Scalar(0), "Dirichlet"), "right": (dphi_dx, "Neumann")},
    }
    model.initial_conditions = {y: pybamm.Scalar(Y_0), phi: pybamm.Scalar(0)}
    model.events = bound_events("y", y, closure.mixing)
    x = domain.spatial_variable
    model.variables = {
        "y": y,
        "x": x,
        "Left y": pybamm.BoundaryValue(y, "left"),
        "Right y": pybamm.BoundaryValue(y, "right"),
        "Voltage [V]": pybamm.BoundaryValue(phi, "right"),
        "Mean y": pybamm.Integral(y, x) / L,
    }
    geometry = pybamm.Geometry(domain.geometry(0, L))
    mesh = pybamm.Mesh(geometry, {domain.name: pybamm.Uniform1DSubMesh}, {x: n_points})
    pybamm.Discretisation(mesh, {domain.name: pybamm.FiniteVolume()}).process_model(
        model
    )
    return model


def steady_state(closure, efficiency=1.0):
    model = polarisation_cell(closure, efficiency)
    t_end = 20 * L**2 / (efficiency * closure.D)
    solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
    return solver.solve(model, [0, t_end], t_interp=np.linspace(0, t_end, 11))


def test_polarisation_conserves_salt():
    solution = steady_state(electrolyte())
    np.testing.assert_allclose(solution["Mean y"].entries, Y_0, rtol=1e-11)


@pytest.mark.parametrize("efficiency", [1.0, 0.3])
def test_dilute_polarisation_matches_analytical_steady_state(efficiency):
    closure = electrolyte(mixing=SolvationMixture(kappa=0.0))
    solution = steady_state(closure, efficiency)
    # N = i / F everywhere: dy/dx = -(1 - t) i / (F D c_tot), efficiency included
    slope = -(1 - closure.t_plus) * I_APP / (F * efficiency * closure.D * closure.c_tot)
    x = solution["x"].entries[:, -1]
    np.testing.assert_allclose(
        solution["y"].entries[:, -1], Y_0 + slope * (x - L / 2), rtol=1e-8
    )
    # i = -S c grad y - sigma grad phi with y linear:
    # phi(L) = -(R T / F) (2 t - 1) ln(y_R / y_L) - i ln(y_R / y_L) / (Lambda c slope)
    y_left, y_right = Y_0 - slope * L / 2, Y_0 + slope * L / 2
    log_ratio = np.log(y_right / y_left)
    ohmic = (
        I_APP
        * log_ratio
        / (efficiency * closure.molar_conductivity * closure.c_tot * slope)
    )
    diffusion = R * T / F * (2 * closure.t_plus - 1) * log_ratio
    # phi is extrapolated to the boundary from finite volumes on 40 points
    assert solution["Voltage [V]"].entries[-1] == pytest.approx(
        -ohmic - diffusion, rel=5e-4
    )


def test_solvation_reduces_polarisation():
    # Gamma_e > 1 raises the effective diffusivity, so the same current needs a
    # smaller concentration difference.
    def difference(kappa):
        solution = steady_state(electrolyte(mixing=SolvationMixture(kappa=kappa)))
        return solution["Left y"].entries[-1] - solution["Right y"].entries[-1]

    assert 0 < difference(4.0) < difference(0.0)
