"""Interfacial kinetics (SEI 2, Eq. 17)."""

import numpy as np

from ..constitutive.thermodynamics import F, R


def butler_volmer(j0, eta, T, alpha=0.5):
    """Current density j [A.m-2] at overpotential ``eta`` [V], anodic-positive:

    j = j0 [exp((1 - alpha) F eta / (R T)) - exp(-alpha F eta / (R T))].
    """
    scaled = F * eta / (R * T)
    return j0 * (np.exp((1 - alpha) * scaled) - np.exp(-alpha * scaled))


def overpotential(j, j0, T):
    """Overpotential [V] at which symmetric Butler-Volmer kinetics
    (alpha = 1/2) give the current density ``j``:

        eta = (2 R T / F) arcsinh(j / (2 j0)).

    This is the form to use when an interfacial unknown is algebraic. The
    residual eta(j) - (delta phi - U) is linear in the potentials and grows
    only logarithmically in j, where j(eta) - j grows exponentially in the
    potentials.
    """
    return 2 * R * T / F * np.arcsinh(j / (2 * j0))
