import numpy as np
import pybamm
import pytest

from pybamm_net.constitutive import (
    GradientEnergy,
    LatticeGas,
    MixingFunction,
    RedlichKister,
    SolvationMixture,
    available_mixing_functions,
    from_ocp,
    mixing_function,
    register,
)
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.geometry import Domain

T = 298.15


def lattice_gas_ocp(y, beta=1.5, U0=0.2):
    """OCP [V] whose mixing function is the lattice gas."""
    return U0 - R * T / F * (np.log(y / (1 - y)) + beta * (2 * y - 1))


# Nine Redlich-Kister coefficients of the size of the fitted NET positive electrode.
RK_A9 = [-0.72, 0.25, 0.047, 0.29, -0.87, -0.48, 0.78, 1.19, -1.0]

# Every mixing function of the module, to be checked against Gamma = y df/dy.
MIXING_FUNCTIONS = {
    "ideal lattice (SEI)": LatticeGas(),
    "lattice gas, beta > 0": LatticeGas(beta=1.5),
    "lattice gas, beta < 0": LatticeGas(beta=-3.0),
    "dilute electrolyte": SolvationMixture(kappa=0.0),
    "solvation, kappa = 4": SolvationMixture(kappa=4.0),
    "from_ocp": from_ocp(lattice_gas_ocp, T),
    "Redlich-Kister, no terms": RedlichKister(omega=0.4),
    "Redlich-Kister, 1 term": RedlichKister(A=[0.7], gamma=2.0),
    "Redlich-Kister, 2 terms": RedlichKister(A=[0.7, -0.3], gamma=2.0, omega=0.4),
    "Redlich-Kister, 3 terms": RedlichKister(A=[0.7, -0.3, 0.5], omega=1.8),
    "Redlich-Kister, 9 terms": RedlichKister(A=RK_A9, gamma=30.4, omega=0.134),
}
all_mixing_functions = pytest.mark.parametrize(
    "mix", MIXING_FUNCTIONS.values(), ids=MIXING_FUNCTIONS.keys()
)


def occupancies(mix, n=41):
    """Points strictly inside the domain, reaching close to both ends."""
    lower, upper = mix.domain
    return lower + (upper - lower) * np.linspace(1e-3, 1 - 1e-3, n)


# Closed forms -------------------------------------------------------------------


def test_lattice_gas_closed_form():
    mix = LatticeGas(beta=1.5)
    assert mix.f(0.2) == pytest.approx(np.log(0.25) - 0.9)
    assert mix.Gamma(0.2) == pytest.approx(1.85)
    assert mix.f(0.5) == 0
    assert mix.domain == (0.0, 1.0)


def test_ideal_lattice_is_sei_mixing_function():
    # SEI 2, Eq. (13)
    y = occupancies(LatticeGas())
    np.testing.assert_allclose(LatticeGas().f(y), np.log(y / (1 - y)))
    np.testing.assert_allclose(LatticeGas().Gamma(y), 1 + y / (1 - y))


def test_solvation_closed_form():
    # SEI 2, Eq. (14)
    mix = SolvationMixture(kappa=4.0)
    assert mix.f(0.1) == pytest.approx(np.log(0.1) - 4 * np.log(0.8))
    assert mix.Gamma(0.1) == pytest.approx(2.0)
    y = occupancies(mix)
    np.testing.assert_allclose(mix.Gamma(y), 1 + 2 * 4.0 * y / (1 - 2 * y))
    assert mix.domain == (0.0, 0.5)


def test_solvation_Gamma_has_the_factor_y():
    # fixed_sei has 1 + 2 kappa / (1 - 2 y), which is wrong.
    assert SolvationMixture(kappa=4.0).Gamma(0.1) != pytest.approx(1 + 8 / 0.8)


def test_dilute_limit():
    mix = SolvationMixture(kappa=0.0)
    y = occupancies(mix)
    np.testing.assert_allclose(mix.f(y), np.log(y))
    np.testing.assert_allclose(mix.Gamma(y), 1.0)


def test_lattice_gas_stability_threshold():
    y = occupancies(LatticeGas())
    assert np.all(LatticeGas(beta=-1.99).Gamma(y) > 0)
    assert np.any(LatticeGas(beta=-2.01).Gamma(y) < 0)


# Gamma = y df/dy ----------------------------------------------------------------


@all_mixing_functions
def test_Gamma_is_y_dfdy_by_automatic_differentiation(mix):
    y = occupancies(mix)
    state = pybamm.StateVector(slice(0, y.size))
    dfdy = mix.f(state).diff(state).evaluate(y=y.reshape(-1, 1)).ravel()
    np.testing.assert_allclose(mix.Gamma(y), y * dfdy, rtol=1e-10)


@all_mixing_functions
def test_Gamma_is_y_dfdy_by_finite_differences(mix):
    y = occupancies(mix)
    h = 1e-6 * (mix.domain[1] - mix.domain[0])
    dfdy = (mix.f(y + h) - mix.f(y - h)) / (2 * h)
    np.testing.assert_allclose(mix.Gamma(y), y * dfdy, rtol=1e-5)


# Numbers and PyBaMM symbols -----------------------------------------------------


@all_mixing_functions
@pytest.mark.parametrize("method", ["f", "Gamma", "activity"])
def test_symbols_agree_with_numbers(mix, method):
    y = occupancies(mix)
    c_max = 3e4
    # The occupancy as it appears in a model: an expression, not a leaf.
    occupancy = pybamm.StateVector(slice(0, y.size)) / c_max
    symbol = getattr(mix, method)(occupancy)
    assert isinstance(symbol, pybamm.Symbol)
    np.testing.assert_allclose(
        symbol.evaluate(y=(c_max * y).reshape(-1, 1)).ravel(),
        getattr(mix, method)(y),
        rtol=1e-12,
    )


@all_mixing_functions
def test_scalar_in_scalar_out(mix):
    y = float(np.mean(mix.domain))
    for value in (mix.f(y), mix.Gamma(y), mix.activity(y)):
        assert np.ndim(value) == 0
        assert np.isfinite(float(value))


@all_mixing_functions
def test_activity_is_exp_f(mix):
    y = occupancies(mix)
    np.testing.assert_allclose(mix.activity(y), np.exp(mix.f(y)))


def test_parameters_may_be_pybamm_parameters():
    kappa = pybamm.Parameter("Electrolyte solvation number [-]")
    Gamma = SolvationMixture(kappa=kappa).Gamma(pybamm.Scalar(0.1))
    values = pybamm.ParameterValues({"Electrolyte solvation number [-]": 4.0})
    assert values.process_symbol(Gamma).evaluate() == pytest.approx(2.0)


# Redlich-Kister -----------------------------------------------------------------


def test_redlich_kister_closed_form():
    # Two terms by hand: h = A1 + A2 u, h' = 2 A2, with u = 2 y - 1.
    A1, A2, gamma, omega, y = 0.7, -0.3, 2.0, 0.4, 0.2
    s = omega + (1 - omega) * y
    entropy = np.log(y / s) - omega * np.log(omega * (1 - y) / s)
    h = A1 + A2 * (2 * y - 1)
    enthalpy = (1 - 2 * y) * h + y * (1 - y) * 2 * A2
    mix = RedlichKister(A=[A1, A2], gamma=gamma, omega=omega)
    assert mix.f(y) == pytest.approx(entropy + gamma * enthalpy)
    assert mix.domain == (0.0, 1.0)


@pytest.mark.parametrize("n_terms", [0, 1, 2, 5, 13])
def test_redlich_kister_number_of_terms(n_terms):
    mix = RedlichKister(A=np.linspace(-1, 1, n_terms))
    assert mix.n_terms == n_terms
    assert isinstance(mix.A, tuple)


def test_redlich_kister_reduces_to_lattice_gas():
    y = occupancies(LatticeGas())
    mix = RedlichKister(A=[0.75], gamma=-2.0)
    exact = LatticeGas(beta=1.5)
    np.testing.assert_allclose(mix.f(y), exact.f(y), atol=1e-12)
    np.testing.assert_allclose(mix.Gamma(y), exact.Gamma(y), rtol=1e-12)


def test_redlich_kister_trailing_zeros_change_nothing():
    y = occupancies(LatticeGas())
    short = RedlichKister(A=[0.7, -0.3], gamma=2.0, omega=0.4)
    padded = RedlichKister(A=[0.7, -0.3, 0.0, 0.0], gamma=2.0, omega=0.4)
    np.testing.assert_allclose(padded.f(y), short.f(y), rtol=1e-14)
    np.testing.assert_allclose(padded.Gamma(y), short.Gamma(y), rtol=1e-14)


def test_redlich_kister_from_parameters():
    mix = RedlichKister.from_parameters("Positive", 3)
    assert mix.n_terms == 3
    values = pybamm.ParameterValues(
        {
            "Positive enthalpy parameter [-]": 2.0,
            "Positive electrode omega [-]": 0.4,
            "Positive electrode A1 [-]": 0.7,
            "Positive electrode A2 [-]": -0.3,
            "Positive electrode A3 [-]": 0.5,
        }
    )
    exact = RedlichKister(A=[0.7, -0.3, 0.5], gamma=2.0, omega=0.4)
    for method in ("f", "Gamma"):
        symbol = values.process_symbol(getattr(mix, method)(pybamm.Scalar(0.3)))
        assert symbol.evaluate() == pytest.approx(getattr(exact, method)(0.3))


# from_ocp -----------------------------------------------------------------------


def test_from_ocp_recovers_the_lattice_gas():
    mix = from_ocp(lattice_gas_ocp, T)
    exact = LatticeGas(beta=1.5)
    y = occupancies(mix)
    np.testing.assert_allclose(mix.f(y), exact.f(y), atol=1e-12)
    np.testing.assert_allclose(mix.Gamma(y), exact.Gamma(y), rtol=1e-12)
    assert mix.U_ref == pytest.approx(0.2)


def test_from_ocp_reference_occupancy():
    mix = from_ocp(lattice_gas_ocp, T, y_ref=0.3)
    exact = LatticeGas(beta=1.5)
    assert mix.f(0.3) == pytest.approx(0.0, abs=1e-14)
    y = occupancies(mix)
    np.testing.assert_allclose(mix.f(y), exact.f(y) - exact.f(0.3), atol=1e-12)


def test_from_ocp_with_explicit_derivative():
    def dUdy(y):
        return -R * T / F * (1 / (y * (1 - y)) + 3.0)

    y = occupancies(LatticeGas())
    np.testing.assert_allclose(
        from_ocp(lattice_gas_ocp, T, dUdy=dUdy).Gamma(y), LatticeGas(1.5).Gamma(y)
    )


def test_from_ocp_linear_ocp():
    # Constant derivative: the symbolic derivative does not depend on y.
    mix = from_ocp(lambda y: 1.0 - 0.5 * y, T)
    y = occupancies(mix)
    Gamma = mix.Gamma(y)
    assert Gamma.shape == y.shape
    np.testing.assert_allclose(Gamma, 0.5 * F / (R * T) * y)


def test_from_ocp_function_parameter():
    def U(y):
        return pybamm.FunctionParameter("Negative electrode OCP [V]", {"sto": y})

    mix = from_ocp(U, T, domain=(0.01, 0.99))
    assert mix.domain == (0.01, 0.99)
    y = pybamm.StateVector(slice(0, 5)) / 3e4
    values = pybamm.ParameterValues({"Negative electrode OCP [V]": lattice_gas_ocp})
    sto = np.linspace(0.1, 0.9, 5)
    for method in ("f", "Gamma"):
        symbol = values.process_symbol(getattr(mix, method)(y))
        np.testing.assert_allclose(
            symbol.evaluate(y=(3e4 * sto).reshape(-1, 1)).ravel(),
            getattr(LatticeGas(1.5), method)(sto),
            rtol=1e-10,
            atol=1e-12,
        )


# Registry -----------------------------------------------------------------------


def test_registry():
    assert {"lattice gas", "solvation", "Redlich-Kister"} <= set(
        available_mixing_functions()
    )
    assert mixing_function("lattice gas", beta=1.5) == LatticeGas(beta=1.5)
    assert mixing_function("solvation", kappa=4.0) == SolvationMixture(kappa=4.0)
    with pytest.raises(KeyError, match="Unknown mixing function 'nope'"):
        mixing_function("nope")


def test_register_rejects_duplicates():
    with pytest.raises(ValueError, match="already registered"):
        register("lattice gas")(LatticeGas)


def test_mixing_function_is_abstract():
    with pytest.raises(TypeError):
        MixingFunction()


def test_species_log_activities():
    y = np.array([0.05, 0.2])
    # the free solvent of the solvation mixture, whatever the solvation number
    for kappa in (0.0, 4.0):
        declared = SolvationMixture(kappa).species_log_activities(y)
        assert set(declared) == {"solvent"}
        np.testing.assert_allclose(declared["solvent"], np.log(1 - 2 * y))
    # the other mixing functions declare none
    assert LatticeGas(1.0).species_log_activities(y) == {}
    assert RedlichKister(A=[1.0]).species_log_activities(y) == {}


# Free energy and the miscibility gap --------------------------------------------


@pytest.mark.parametrize("beta", [0.0, 1.5, -3.0, -4.5])
def test_free_energy_of_the_lattice_gas_integrates_f(beta):
    mixing = LatticeGas(beta)
    y, h = np.linspace(0.01, 0.99, 50), 1e-6
    np.testing.assert_allclose(
        (mixing.g(y + h) - mixing.g(y - h)) / (2 * h), mixing.f(y), atol=1e-7
    )
    # regular solution: entropy of the lattice and -beta y (1 - y)
    assert mixing.g(0.5) == pytest.approx(-np.log(2) - beta / 4)
    assert isinstance(mixing.g(pybamm.Variable("y")), pybamm.Symbol)


def test_free_energy_is_not_given_by_every_mixing_function():
    with pytest.raises(NotImplementedError, match="SolvationMixture does not give"):
        SolvationMixture(4.0).g(0.1)


@pytest.mark.parametrize("beta", [-2.5, -3.0, -4.5, -8.0])
def test_spinodal_is_where_the_thermodynamic_factor_changes_sign(beta):
    mixing = LatticeGas(beta)
    lower, upper = mixing.spinodal()
    assert 0 < lower < 0.5 < upper < 1
    assert lower + upper == pytest.approx(1)
    for y in (lower, upper):
        assert mixing.Gamma(y) == pytest.approx(0, abs=1e-12)
    assert mixing.Gamma((lower + upper) / 2) < 0 < mixing.Gamma(lower / 2)


@pytest.mark.parametrize("beta", [-2.5, -3.0, -4.5, -8.0])
def test_binodal_is_the_common_tangent(beta):
    mixing = LatticeGas(beta)
    lower, upper = mixing.binodal()
    # outside the spinodal, where each phase is stable
    assert 0 < lower < mixing.spinodal()[0]
    assert mixing.spinodal()[1] < upper < 1
    # same chemical potential ...
    assert mixing.f(lower) == pytest.approx(mixing.f(upper), abs=1e-12)
    # ... and same intercept of the tangent, g - f y: one line touches g twice
    assert mixing.g(lower) - mixing.f(lower) * lower == pytest.approx(
        mixing.g(upper) - mixing.f(upper) * upper, abs=1e-12
    )
    # the tangent lies below g everywhere between them
    y = np.linspace(lower, upper, 101)[1:-1]
    tangent = mixing.g(lower) + mixing.f(lower) * (y - lower)
    assert np.all(mixing.g(y) > tangent)


def test_binodal_closes_at_the_critical_interaction_parameter():
    lower, upper = LatticeGas(-2.0001).binodal()
    assert lower == pytest.approx(0.5, abs=0.01)
    assert upper == pytest.approx(0.5, abs=0.01)
    assert LatticeGas.BETA_CRITICAL == -2.0


@pytest.mark.parametrize("beta", [-2.0, 0.0, 1.5])
def test_no_miscibility_gap_above_the_critical_interaction_parameter(beta):
    for method in ("spinodal", "binodal"):
        with pytest.raises(ValueError, match="miscibility gap only for beta"):
            getattr(LatticeGas(beta), method)()
    with pytest.raises(TypeError, match="not a symbol"):
        LatticeGas(pybamm.Parameter("beta")).binodal()


# Gradient energy ----------------------------------------------------------------

L_SLAB = 1e-7  # [m]


def on_a_slab(expression, y_profile, n_points=200):
    """Discretise ``expression`` in y on a slab with y = y_profile(x) and no
    gradient at its ends; returns its values and the nodes."""
    domain = Domain("separator")
    y = pybamm.Variable("y", domain=domain.name)
    model = pybamm.BaseModel()
    model.rhs = {y: pybamm.Scalar(0) * y}
    model.initial_conditions = {y: y_profile(domain.spatial_variable)}
    model.boundary_conditions = {
        y: {side: (pybamm.Scalar(0), "Neumann") for side in ("left", "right")}
    }
    model.variables = {"result": expression(y, domain), "y": y}
    mesh = pybamm.Mesh(
        pybamm.Geometry(domain.geometry(0, L_SLAB)),
        {domain.name: pybamm.Uniform1DSubMesh},
        {domain.spatial_variable: n_points},
    )
    pybamm.Discretisation(mesh, {domain.name: pybamm.FiniteVolume()}).process_model(
        model
    )
    solution = pybamm.IDAKLUSolver().solve(model, [0, 1])
    return solution["result"].entries[..., 0].ravel(), mesh[domain.name].nodes


def test_gradient_energy_chemical_potential():
    mixing, length = LatticeGas(-4.5), 4e-9
    energy = GradientEnergy(mixing, length)
    k = np.pi / L_SLAB

    def profile(x):
        return 0.5 + 0.3 * np.cos(k * x)

    mu, x = on_a_slab(lambda y, _: energy.chemical_potential(y), profile)
    y = profile(x)
    # mu = f(y) - l^2 y'', with y'' = -k^2 (y - 1/2)
    exact = mixing.f(y) + length**2 * k**2 * (y - 0.5)
    np.testing.assert_allclose(mu, exact, atol=1e-6)


def test_gradient_energy_without_length_is_the_mixing_function():
    mixing = LatticeGas(-4.5)
    y = pybamm.Variable("y", domain="separator")
    assert GradientEnergy(mixing, 0.0).chemical_potential(y) == mixing.f(y)


def test_gradient_energy_free_energy_integrates_the_gradient_term():
    mixing, length = LatticeGas(-4.5), 5e-8
    energy = GradientEnergy(mixing, length)
    k = np.pi / L_SLAB

    def profile(x):
        return 0.5 + 0.3 * np.cos(k * x)

    total, _ = on_a_slab(
        lambda y, domain: pybamm.Integral(
            energy.free_energy_density(y), domain.spatial_variable
        ),
        profile,
    )
    # int g + l^2 / 2 y'^2, with int y'^2 = (0.3 k)^2 L / 2
    fine = np.linspace(0, L_SLAB, 20001)
    g = mixing.g(profile(fine))
    exact = (
        np.sum((g[1:] + g[:-1]) / 2) * (fine[1] - fine[0])
        + length**2 / 2 * (0.3 * k) ** 2 * L_SLAB / 2
    )
    assert total[0] == pytest.approx(exact, rel=1e-4)
    # the gradient term is a good part of it: the check is not of g alone
    assert length**2 / 2 * (0.3 * k) ** 2 * L_SLAB / 2 > 0.1 * abs(exact)


def test_interface_width():
    mixing = LatticeGas(-4.5)
    width = GradientEnergy(mixing, 3e-9).interface_width()
    lower, upper = mixing.binodal()
    barrier = mixing.g(0.5) - mixing.g(lower)
    assert width == pytest.approx(3e-9 * (upper - lower) / np.sqrt(2 * barrier))
    # about the gradient length, and proportional to it
    assert width == pytest.approx(3.107e-9, rel=1e-3)
    assert GradientEnergy(mixing, 6e-9).interface_width() == pytest.approx(2 * width)
    # wider as the gap closes
    assert GradientEnergy(LatticeGas(-2.5), 3e-9).interface_width() > 2 * width
    with pytest.raises(NotImplementedError, match="lattice gas only"):
        GradientEnergy(SolvationMixture(4.0), 3e-9).interface_width()
    with pytest.raises(ValueError, match="miscibility gap"):
        GradientEnergy(LatticeGas(0.0), 3e-9).interface_width()
