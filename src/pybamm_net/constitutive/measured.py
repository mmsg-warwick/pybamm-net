"""Measured properties as coefficients of the laws of the theory.

A parameter set may tabulate properties that the theory does not take as
given: a chemical diffusivity, which is a mobility times a thermodynamic
factor, or a conductivity, which is a mobility times a concentration. The
functions here turn them into the coefficients of the laws, so that a model is
always written with the laws and the measurements only give their values, and
say whether what they give satisfies the second law.

This route is provisional. It is here so that the cell of the paper, whose
parameter set is one of measured properties, can be reproduced. It is not the
recommended way to parametrise a model: curves measured separately need not
agree with each other, and the coefficients they imply can satisfy the second
law without being plausible. Fit the parameters of the laws to the data
instead.

The functions they return take the arguments that the models give the
corresponding parameters, and apply to numbers and to PyBaMM symbols.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pybamm

from .thermodynamics import F, MixingFunction
from .transport import TwoCarrierTransport


def _value(parameter, *arguments):
    """A parameter of a parameter set, which may be a number or a function."""
    return parameter(*arguments) if callable(parameter) else parameter


def reference_diffusivity(
    diffusivity: Callable | float, mixing: MixingFunction
) -> Callable:
    """Reference diffusivity D0 of :class:`LatticeDiffusion` from a measured
    chemical diffusivity D,

        D0(y, T) = D(y, T) / (y (1 - y) Gamma(y)),

    with Gamma the thermodynamic factor of ``mixing``, so that the law gives
    back the flux -c_max D grad y that was measured.

    Parameters
    ----------
    diffusivity
        Chemical diffusivity [m2.s-1] as a function of occupancy and
        temperature [K], or a number.
    mixing
        Mixing function of the phase.
    """

    def D0(y, T):
        return _value(diffusivity, y, T) / (y * (1 - y) * mixing.Gamma(y))

    return D0


def charge_mobility(conductivity: Callable | float) -> Callable:
    """Charge mobility lambda of :class:`TwoCarrierTransport` from a measured
    conductivity sigma,

        lambda(c, T) = sigma(c, T) / (F c).

    Parameters
    ----------
    conductivity
        Conductivity [S.m-1] as a function of concentration [mol.m-3] and
        temperature [K].
    """

    def lambda_(c, T):
        return _value(conductivity, c, T) / (F * c)

    return lambda_


def two_carrier_diffusivity(
    diffusivity: Callable | float, mixing: MixingFunction, c_tot: Any
) -> Callable:
    """Diffusivity D of :class:`TwoCarrierTransport` from a measured one that
    contains the thermodynamic factor,

        D(c, T) = D_measured(c, T) / Gamma(c / c_tot).

    Parameters
    ----------
    diffusivity
        Measured diffusivity [m2.s-1] as a function of concentration [mol.m-3]
        and temperature [K].
    mixing
        Mixing function of the phase.
    c_tot
        Total site concentration [mol.m-3].
    """

    def D(c, T):
        return _value(diffusivity, c, T) / mixing.Gamma(c / c_tot)

    return D


def evaluate(function: Callable, *arguments) -> np.ndarray:
    """Values of a function of a parameter set at numbers: the first argument
    may be an array, and the function may be written with NumPy or with
    PyBaMM."""
    first = np.atleast_1d(np.asarray(arguments[0], dtype=float))
    state = pybamm.StateVector(slice(0, first.size))
    result = _value(function, state, *arguments[1:])
    if isinstance(result, pybamm.Symbol):
        result = result.evaluate(y=first.reshape(-1, 1))
    return np.broadcast_to(np.asarray(result, dtype=float).ravel(), first.shape)


def lattice_diffusion_is_dissipative(
    D0: Callable, mixing: MixingFunction, y, T=298.15
) -> bool:
    """Whether :class:`LatticeDiffusion` with the reference diffusivity ``D0``
    satisfies the second law at the occupancies ``y``, and the phase is stable
    there: the mobility D0 y (1 - y) and the thermodynamic factor of ``mixing``
    are both positive."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    mobility = evaluate(D0, y, T) * y * (1 - y)
    return bool(np.all(mobility > 0) and np.all(np.asarray(mixing.Gamma(y)) > 0))


def two_carrier_is_dissipative(
    D: Callable, lambda_: Callable, t_plus: float, c, T=298.15
) -> bool:
    """Whether :class:`TwoCarrierTransport` with the diffusivity ``D`` and the
    charge mobility ``lambda_`` satisfies the second law at the
    concentrations ``c`` [mol.m-3]: the matrix of the Onsager coefficients
    behind them is positive semi-definite at each."""
    c = np.atleast_1d(np.asarray(c, dtype=float))
    for D_c, lambda_c in zip(evaluate(D, c, T), evaluate(lambda_, c, T), strict=True):
        closure = TwoCarrierTransport(None, 1.0, D_c, lambda_c, t_plus, T)
        if not closure.is_dissipative:
            return False
    return True
