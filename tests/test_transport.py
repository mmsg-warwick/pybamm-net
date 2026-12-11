import numpy as np
import pybamm
import pytest

from pybamm_net.constitutive import (
    LatticeDiffusion,
    LatticeGas,
    LatticeMobility,
    MeasuredDiffusion,
    MeasuredTwoCarrierTransport,
    OnsagerCoefficients,
    SolvationMixture,
    TwoCarrierTransport,
    bound_events,
    occupancy,
    ohmic_current,
    transference_number_without_coupling,
)
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.geometry import Domain
from pybamm_net.species import Balance
from pybamm_net.species.sei2 import ELECTROLYTE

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


# Measured properties ------------------------------------------------------------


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


# The potential drop along a path --------------------------------------------------


def sei_layer(**kwargs):
    """A layer like the SEI of the paper: an ideal lattice that conducts ions
    and nearly blocks electrons."""
    molar_conductivity = 1.5e-7  # [S.m2.mol-1]
    t = transference_number_without_coupling(1e-20, molar_conductivity, T)
    defaults = {
        "mixing": LatticeGas(),
        "c_tot": 1000.0,
        "D": 1e-20,
        "lambda_": molar_conductivity / F,
        "t_plus": t,
        "T": T,
    }
    return TwoCarrierTransport(**(defaults | kwargs))


@pytest.mark.parametrize(
    ("closure", "length", "scale"),
    [(electrolyte(), 1e-4, 30.0), (sei_layer(), 5e-9, 3.0)],
    ids=["electrolyte", "SEI"],
)
@pytest.mark.parametrize("planar", [True, False])
def test_potential_drop_is_the_current_law_integrated(closure, length, scale, planar):
    """Build phi(s) from the closed form at every point of a path, then recover
    the current from Eq. (11a) by finite differences."""
    s = np.linspace(0.0, length, 8001)
    y = 0.2 + 0.15 * np.sin(s / length) + 0.1 * s / length
    radius = 2 * length + s
    # a layer that stores no charge: the current is uniform on a plane, and
    # falls as 1 / r^2 on a sphere
    current = scale * (np.ones_like(s) if planar else (radius[-1] / radius) ** 2)
    integrand = current / closure.conductivity(y)
    steps = np.diff(s) * (integrand[1:] + integrand[:-1]) / 2
    ohmic = np.concatenate([[0.0], np.cumsum(steps)])
    phi = closure.potential_drop(ohmic, y[0], y)

    recovered = -closure.diffusion_coefficient(y) * np.gradient(
        y, s
    ) - closure.conductivity(y) * np.gradient(phi, s)
    np.testing.assert_allclose(recovered[5:-5], current[5:-5], rtol=1e-4)


def test_potential_drop_limits():
    closure = electrolyte()
    # uniform composition: Ohm's law
    assert closure.potential_drop(0.02, 0.1, 0.1) == pytest.approx(-0.02)
    # no current: the diffusion potential, which vanishes at t = 1/2
    drop = closure.potential_drop(0.0, 0.05, 0.1)
    mixing = closure.mixing
    assert drop == pytest.approx(
        -R * T / F * (2 * 0.2594 - 1) * (mixing.f(0.1) - mixing.f(0.05))
    )
    assert electrolyte(t_plus=0.5).potential_drop(0.0, 0.05, 0.1) == 0
    # reversing the path reverses the drop
    assert closure.potential_drop(-0.02, 0.1, 0.05) == pytest.approx(
        -closure.potential_drop(0.02, 0.05, 0.1)
    )


def test_potential_drop_accepts_symbols_and_the_measured_closure():
    y = pybamm.Variable("y")
    drop = measured_electrolyte(electrolyte()).potential_drop(
        pybamm.Variable("ohmic"), 0.1, y
    )
    assert isinstance(drop, pybamm.Symbol)
    assert measured_electrolyte(electrolyte()).potential_drop(
        0.02, 0.05, 0.1
    ) == pytest.approx(electrolyte().potential_drop(0.02, 0.05, 0.1))


def test_transference_number_without_coupling():
    D, molar_conductivity = 1e-20, 1.5e-7
    t = transference_number_without_coupling(D, molar_conductivity, T)
    assert 0.5 <= t < 1
    assert 1 - t == pytest.approx(D * F**2 / (2 * molar_conductivity * R * T), rel=1e-3)
    # it is the parameter set with no cross-coefficient, for either root
    for root in (t, 1 - t):
        onsager = sei_layer(t_plus=root).onsager
        assert abs(onsager.D12) < 1e-12 * max(onsager.D11, onsager.D22)
        assert sei_layer(t_plus=root).is_dissipative
    # the largest diffusivity a conductivity allows gives t = 1/2
    D_max = molar_conductivity * R * T / (2 * F**2)
    assert transference_number_without_coupling(
        D_max, molar_conductivity, T
    ) == pytest.approx(0.5, abs=1e-7)
    with pytest.raises(ValueError, match="must not exceed 1"):
        transference_number_without_coupling(1.01 * D_max, molar_conductivity, T)
    symbol = transference_number_without_coupling(
        pybamm.Parameter("D"), molar_conductivity, T
    )
    assert isinstance(symbol, pybamm.Symbol)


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


# The diffusion potential ----------------------------------------------------------


@pytest.mark.parametrize("which", ["electrolyte", "SEI"])
def test_current_is_the_gradient_of_the_potential_with_the_diffusion_potential(which):
    """i = -sigma grad [phi + diffusion_potential(y)], checked on profiles by
    finite differences against the current law written out."""
    if which == "electrolyte":
        closure = TwoCarrierTransport(
            SolvationMixture(4.0), 1.6e4, D=3e-10, lambda_=6e-10, t_plus=0.3
        )
        y_of = lambda s: 0.05 + 0.03 * s  # noqa: E731
    else:
        closure = TwoCarrierTransport(
            LatticeGas(), 1000.0, D=1e-17, lambda_=1.5e-9, t_plus=0.9
        )
        y_of = lambda s: 0.5 - 0.3 * s**2  # noqa: E731
    phi_of = lambda s: 0.01 * np.sin(2 * s)  # noqa: E731
    s, h = np.linspace(0.1, 0.9, 9), 1e-6
    d = lambda g: (g(s + h) - g(s - h)) / (2 * h)  # noqa: E731
    y = y_of(s)
    written_out = -closure.diffusion_coefficient(y) * d(y_of) - closure.conductivity(
        y
    ) * d(phi_of)
    reduced = lambda x: phi_of(x) + closure.diffusion_potential(y_of(x))  # noqa: E731
    np.testing.assert_allclose(
        -closure.conductivity(y) * d(reduced), written_out, rtol=1e-6
    )


def test_diffusion_potential_gives_the_potential_drop():
    closure = TwoCarrierTransport(
        LatticeGas(), 1000.0, D=1e-17, lambda_=1.5e-9, t_plus=0.9
    )
    drop = closure.potential_drop(0.0, 0.2, 0.6)
    assert drop == pytest.approx(
        closure.diffusion_potential(0.2) - closure.diffusion_potential(0.6)
    )


# Diffusion driven by a chemical potential ---------------------------------------


def test_lattice_mobility():
    closure = LatticeMobility(c_max=3e4, D0=1e-14)
    assert closure.mobility(0.2) == pytest.approx(3e4 * 1e-14 * 0.2 * 0.8)
    # both an empty and a full lattice stop the lithium
    assert closure.mobility(0.0) == closure.mobility(1.0) == 0
    y = pybamm.Variable("y")
    assert closure.mobility(y) == 3e4 * 1e-14 * y * (1 - y)


@pytest.mark.parametrize("beta", [0.0, 1.5, -4.5])
def test_lattice_mobility_along_the_gradient_of_y(beta):
    # M grad f = M f' grad y: the coefficient of grad y is M Gamma / y
    mixing, closure = LatticeGas(beta), LatticeMobility(c_max=3e4, D0=1e-14)
    y, h = np.linspace(0.05, 0.95, 19), 1e-6
    slope = (mixing.f(y + h) - mixing.f(y - h)) / (2 * h)
    np.testing.assert_allclose(
        closure.gradient_coefficient(y, mixing), closure.mobility(y) * slope, rtol=1e-7
    )
    # an ideal lattice diffuses with D0, whatever its filling
    ideal = closure.gradient_coefficient(y, LatticeGas())
    np.testing.assert_allclose(ideal, 3e4 * 1e-14)
    # backwards inside the spinodal
    assert (closure.gradient_coefficient(0.5, mixing) < 0) == (beta < -2)


def test_lattice_mobility_is_not_that_of_lattice_diffusion():
    # LatticeDiffusion is -c_max D0 y^2 (1 - y) grad mu: a factor y apart
    mixing, y = LatticeGas(1.5), 0.3
    present = LatticeDiffusion(mixing, 3e4, 1e-14).gradient_coefficient(y)
    new = LatticeMobility(3e4, 1e-14).gradient_coefficient(y, mixing)
    assert present == pytest.approx(y * new)
