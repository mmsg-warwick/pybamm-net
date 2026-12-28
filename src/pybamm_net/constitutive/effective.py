"""Effective-property rules.

A rule maps the volume fraction of a phase to its transport efficiency: the
factor by which the microstructure reduces a transport coefficient of that
phase, porosity included (eps / tau for a tortuosity factor tau). Homogenisation
gives it as a tensor, T_e in SEI 2, Eq. (64), and the same tensor multiplies the
diffusivity, the conductivity and the coupling of the electrolyte. The solid has
a rule of its own.

A rule is any callable of the volume fraction, so user functions need no
wrapping. Rules accept and return numbers, arrays or PyBaMM symbols.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

Rule = Callable[[Any], Any]


def bruggeman(exponent: Any = 1.5) -> Rule:
    """Bruggeman rule, eps ** exponent."""

    def rule(volume_fraction):
        return volume_fraction**exponent

    return rule


def tortuosity_factor(tau: Any) -> Rule:
    """A given tortuosity factor, eps / tau."""

    def rule(volume_fraction):
        return volume_fraction / tau

    return rule


def tensor(efficiency, direction=(1.0, 0.0, 0.0)) -> Rule:
    """A given efficiency tensor, such as the solution of a cell problem.

    The models are one-dimensional on the macroscale, so the rule returns the
    component n.T.n along ``direction``, whatever the volume fraction.
    """
    T = np.asarray(efficiency, dtype=float)
    n = np.asarray(direction, dtype=float)
    if T.ndim != 2 or T.shape[0] != T.shape[1] or n.shape != (T.shape[0],):
        msg = (
            f"Expected a square tensor and a direction of the same dimension, "
            f"got shapes {T.shape} and {n.shape}"
        )
        raise ValueError(msg)
    component = float(n @ T @ n / (n @ n))

    def rule(volume_fraction):
        return component + 0 * volume_fraction

    return rule
