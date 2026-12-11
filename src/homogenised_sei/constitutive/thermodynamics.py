"""Mixing functions and thermodynamic factors.

This is the only place where they are defined. Following SEI 2, Eq. (6), the
chemical potential of the mobile species of phase k is

    mu_k = g_k + R T f_k(y_k),        Gamma_k := y_k df_k/dy_k,

with y_k the occupancy, f_k the dimensionless mixing function and Gamma_k the
thermodynamic factor.

Every function here accepts floats, NumPy arrays and PyBaMM symbols, and returns
the same kind of object: they are written with NumPy functions, which PyBaMM
symbols accept. Parameters such as ``beta`` and ``kappa`` may be numbers or
PyBaMM parameters.

Nothing is clipped or floored. Each mixing function declares the open interval
of occupancies on which it is defined (``domain``); keeping the unknowns inside
it is the job of the bounded-variable interface of this layer.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pybamm

#: Faraday constant [C.mol-1] and molar gas constant [J.mol-1.K-1], as in PyBaMM.
F = pybamm.constants.F.value
R = pybamm.constants.R.value


class MixingFunction(ABC):
    """A mixing function f(y) and its thermodynamic factor Gamma(y) = y f'(y)."""

    #: Open interval of occupancies on which f is defined and finite.
    domain: tuple[float, float] = (0.0, 1.0)

    @abstractmethod
    def f(self, y):
        """Dimensionless mixing contribution to the chemical potential."""

    @abstractmethod
    def Gamma(self, y):
        """Thermodynamic factor y df/dy."""

    def activity(self, y):
        """Activity exp(f(y)), relative to the reference state g_k."""
        return np.exp(self.f(y))

    def species_log_activities(self, y) -> dict[str, Any]:
        """Logarithm of the activity of species that do not share the occupancy
        y, under their names, for the reactions that involve them. None by
        default."""
        return {}


_REGISTRY: dict[str, type[MixingFunction]] = {}


def register(name: str):
    """Class decorator that adds a mixing function to the registry."""

    def decorator(cls: type[MixingFunction]) -> type[MixingFunction]:
        if name in _REGISTRY:
            msg = f"A mixing function named {name!r} is already registered"
            raise ValueError(msg)
        _REGISTRY[name] = cls
        return cls

    return decorator


def available_mixing_functions() -> list[str]:
    """Names of the registered mixing functions."""
    return sorted(_REGISTRY)


def mixing_function(name: str, **parameters: Any) -> MixingFunction:
    """Build the registered mixing function ``name`` with the given parameters."""
    try:
        cls = _REGISTRY[name]
    except KeyError:
        msg = (
            f"Unknown mixing function {name!r}; "
            f"available: {available_mixing_functions()}"
        )
        raise KeyError(msg) from None
    return cls(**parameters)


@register("lattice gas")
@dataclass(frozen=True)
class LatticeGas(MixingFunction):
    """Lattice gas with interaction parameter ``beta`` (SEI 2, Eq. 7).

        f = ln(y / (1 - y)) + beta (2 y - 1),    Gamma = 1 / (1 - y) + 2 beta y.

    With ``beta = 0`` this is the ideal lattice of the SEI (SEI 2, Eq. 13). The
    mixture is stable (Gamma > 0 for all y) if and only if ``beta > -2``.
    """

    beta: Any = 0.0

    def f(self, y):
        return np.log(y / (1 - y)) + self.beta * (2 * y - 1)

    def Gamma(self, y):
        return 1 / (1 - y) + 2 * self.beta * y


@register("solvation")
@dataclass(frozen=True)
class SolvationMixture(MixingFunction):
    """Incompressible electrolyte in which each ion binds ``kappa`` solvent
    molecules (SEI 2, Eq. 14).

        f = ln y - kappa ln(1 - 2 y),    Gamma = 1 + 2 kappa y / (1 - 2 y).

    Here y is the salt occupancy c / c_tot, so 1 - 2 y is the free-solvent
    fraction and the domain ends at y = 1/2, where the solvent is exhausted.
    ``kappa = 0`` is the dilute limit, f = ln y and Gamma = 1.
    """

    kappa: Any
    domain = (0.0, 0.5)

    def f(self, y):
        return np.log(y) - self.kappa * np.log(1 - 2 * y)

    def Gamma(self, y):
        return 1 + 2 * self.kappa * y / (1 - 2 * y)

    def species_log_activities(self, y):
        """The free solvent has the activity 1 - 2 y, whatever the solvation
        number (SEI 2, below Table 2)."""
        return {"solvent": np.log(1 - 2 * y)}


def _polynomial(coefficients, u):
    """Sum of coefficients[k] * u**k, by Horner's rule; zero if there are none."""
    total = 0.0
    for coefficient in reversed(coefficients):
        total = total * u + coefficient
    return total


def _derivative(coefficients):
    """Coefficients of d/dy of the polynomial in u = 2 y - 1."""
    return tuple(2 * k * c for k, c in enumerate(coefficients) if k > 0)


@register("Redlich-Kister")
@dataclass(frozen=True)
class RedlichKister(MixingFunction):
    """Generalised lattice entropy with a Redlich-Kister enthalpy of any order.

        f = ln(y / s) - omega ln(omega (1 - y) / s) + gamma d/dy[y (1 - y) h(y)],

        s = omega + (1 - omega) y,    h = sum_k A_k (2 y - 1)^(k - 1),  k = 1..N,

    so that, with u = 2 y - 1,

        Gamma = 1 + omega y / (1 - y) - (1 - omega)^2 y / s
                + gamma y [-2 h + 2 (1 - 2 y) h' + y (1 - y) h''].

    This is the mixing function of the fitted parameter sets of the NET repo
    (``omega``, enthalpy parameter ``gamma`` and coefficients ``A1 ... AN``). The
    number of terms N is the length of ``A``. With ``omega = 1`` and a single
    term it is the lattice gas with ``beta = -gamma A[0]``.

    Parameters
    ----------
    A
        Redlich-Kister coefficients A_1, ..., A_N; any number of terms.
    gamma
        Enthalpy parameter multiplying the Redlich-Kister term.
    omega
        Entropy parameter; 1 gives the ideal lattice entropy.
    """

    A: tuple = ()
    gamma: Any = 1.0
    omega: Any = 1.0

    def __post_init__(self):
        object.__setattr__(self, "A", tuple(self.A))

    @classmethod
    def from_parameters(cls, electrode: str, n_terms: int) -> "RedlichKister":
        """Mixing function with ``n_terms`` coefficients as PyBaMM parameters.

        ``electrode`` is "Negative" or "Positive". The names are those of the NET
        parameter sets: "<electrode> electrode A<k> [-]" for k = 1..n_terms,
        "<electrode> enthalpy parameter [-]" and "<electrode> electrode omega [-]".
        """
        return cls(
            A=tuple(
                pybamm.Parameter(f"{electrode} electrode A{k} [-]")
                for k in range(1, n_terms + 1)
            ),
            gamma=pybamm.Parameter(f"{electrode} enthalpy parameter [-]"),
            omega=pybamm.Parameter(f"{electrode} electrode omega [-]"),
        )

    @property
    def n_terms(self) -> int:
        """Number of Redlich-Kister terms."""
        return len(self.A)

    def f(self, y):
        u = 2 * y - 1
        h = _polynomial(self.A, u)
        dh = _polynomial(_derivative(self.A), u)
        s = self.omega + (1 - self.omega) * y
        entropy = np.log(y / s) - self.omega * np.log(self.omega * (1 - y) / s)
        return entropy + self.gamma * ((1 - 2 * y) * h + y * (1 - y) * dh)

    def Gamma(self, y):
        u = 2 * y - 1
        dA = _derivative(self.A)
        h = _polynomial(self.A, u)
        dh = _polynomial(dA, u)
        ddh = _polynomial(_derivative(dA), u)
        s = self.omega + (1 - self.omega) * y
        entropy = 1 + self.omega * y / (1 - y) - (1 - self.omega) ** 2 * y / s
        enthalpy = -2 * h + 2 * (1 - 2 * y) * dh + y * (1 - y) * ddh
        return entropy + self.gamma * y * enthalpy


@dataclass(frozen=True)
class OCPMixingFunction(MixingFunction):
    """Mixing function of an active material, read off its open-circuit potential.

    Build it with :func:`from_ocp`.
    """

    U: Callable
    T: Any = 298.15
    y_ref: float = 0.5
    dUdy: Callable | None = None
    domain: tuple[float, float] = (0.0, 1.0)

    @property
    def U_ref(self):
        """Open-circuit potential at the reference occupancy [V]."""
        return self.U(self.y_ref)

    def f(self, y):
        return -F / (R * self.T) * (self.U(y) - self.U_ref)

    def Gamma(self, y):
        return -F / (R * self.T) * y * self._dUdy(y)

    def _dUdy(self, y):
        if self.dUdy is not None:
            return self.dUdy(y)
        if not isinstance(y, pybamm.Symbol):
            # Numbers: differentiate symbolically, then evaluate.
            values = np.asarray(y, dtype=float)
            state = pybamm.StateVector(slice(0, values.size))
            dUdy = self._dUdy(state).evaluate(y=values.reshape(-1, 1))
            dUdy = np.broadcast_to(np.asarray(dUdy, dtype=float).ravel(), values.size)
            return dUdy.reshape(values.shape)[()]
        # y is usually an expression such as c / c_max. PyBaMM can differentiate
        # with respect to it only while it survives as a node of U(y), and the
        # simplifications would break it up (2 * (c / c_max) becomes
        # (2 / c_max) * c), silently dropping terms of the derivative. NotConstant
        # keeps it whole; PyBaMM does the same for FunctionParameter derivatives.
        y = pybamm.NotConstant(y)
        return self.U(y).diff(y)


def from_ocp(
    U: Callable,
    T: Any = 298.15,
    *,
    y_ref: float = 0.5,
    dUdy: Callable | None = None,
    domain: tuple[float, float] = (0.0, 1.0),
) -> OCPMixingFunction:
    """Mixing function of an active material from its open-circuit potential.

    For the intercalation reaction, SEI 2 Eqs. (17)-(18) and Table 2 give the
    equilibrium potential (RT/F) (-delta_g + f_e(y_e) - f_s(y_s)), so at fixed
    electrolyte composition the open-circuit potential U(y_s) [V] determines f_s
    up to a constant,

        f(y) = -F (U(y) - U(y_ref)) / (R T),    Gamma(y) = -F y U'(y) / (R T).

    The constant is fixed by f(y_ref) = 0, which the lattice gas satisfies at
    y_ref = 1/2. What is left over, ``U_ref``, belongs in the reaction Gibbs
    energy: F U_ref / (R T) = -delta_g + f_e(y_e) at the electrolyte composition
    at which U was measured.

    Parameters
    ----------
    U
        Open-circuit potential [V] as a function of occupancy, with U decreasing
        where the material is stable. Written with NumPy functions it applies
        to numbers and PyBaMM symbols alike; a ``pybamm.FunctionParameter``
        applies to symbols only.
    T
        Temperature [K] at which U holds.
    y_ref
        Occupancy at which f vanishes.
    dUdy
        Derivative of U, written like U. If omitted, U is differentiated
        symbolically by PyBaMM.
    domain
        Open interval of occupancies on which U is valid.
    """
    return OCPMixingFunction(U=U, T=T, y_ref=y_ref, dUdy=dUdy, domain=domain)
