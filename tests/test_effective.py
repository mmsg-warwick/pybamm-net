import numpy as np
import pybamm
import pytest

from homogenised_sei.constitutive import bruggeman, tensor, tortuosity_factor

RULES = {
    "Bruggeman": (bruggeman(1.5), lambda eps: eps**1.5),
    "tortuosity factor": (tortuosity_factor(2.5), lambda eps: eps / 2.5),
    "tensor": (tensor(np.diag([0.2, 0.3, 0.4])), lambda eps: 0.2 + 0 * eps),
    "user function": (lambda eps: 0.9 * eps**2, lambda eps: 0.9 * eps**2),
}
all_rules = pytest.mark.parametrize(
    ("rule", "expected"), RULES.values(), ids=RULES.keys()
)


@all_rules
def test_rule_on_a_number(rule, expected):
    assert np.ndim(rule(0.3)) == 0
    assert rule(0.3) == pytest.approx(expected(0.3))


@all_rules
def test_rule_on_an_array_keeps_its_shape(rule, expected):
    eps = np.linspace(0.2, 0.6, 5)
    assert rule(eps).shape == eps.shape
    np.testing.assert_allclose(rule(eps), expected(eps))


@all_rules
def test_rule_on_a_symbol_keeps_its_domain(rule, expected):
    eps = pybamm.StateVector(slice(0, 5), domain=["separator"])
    efficiency = rule(eps)
    assert isinstance(efficiency, pybamm.Symbol)
    assert efficiency.domain == ["separator"]
    values = np.linspace(0.2, 0.6, 5)
    np.testing.assert_allclose(
        efficiency.evaluate(y=values.reshape(-1, 1)).ravel(), expected(values)
    )


def test_bruggeman_exponent_may_be_a_parameter():
    b = pybamm.Parameter("Separator Bruggeman coefficient (electrolyte)")
    values = pybamm.ParameterValues(
        {"Separator Bruggeman coefficient (electrolyte)": 1.5}
    )
    efficiency = values.process_symbol(bruggeman(b)(pybamm.Scalar(0.47)))
    assert efficiency.evaluate() == pytest.approx(0.47**1.5)


def test_tensor_component_along_a_direction():
    T = np.array([[0.2, 0.1, 0.0], [0.1, 0.3, 0.0], [0.0, 0.0, 0.4]])
    assert tensor(T)(0.5) == pytest.approx(0.2)
    assert tensor(T, direction=(0, 0, 2))(0.5) == pytest.approx(0.4)
    # n.T.n with n = (1, 1, 0) / sqrt(2)
    assert tensor(T, direction=(1, 1, 0))(0.5) == pytest.approx(0.35)


def test_tensor_checks_shapes():
    with pytest.raises(ValueError, match="square tensor"):
        tensor(np.ones((2, 3)))
    with pytest.raises(ValueError, match="square tensor"):
        tensor(np.eye(2))
