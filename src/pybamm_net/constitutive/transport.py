"""Transport closures: from specific parameters to fluxes and currents.

Underneath, every flux is linear in the gradient of an electrochemical
potential (SEI 2, Eq. 5). Users do not supply mobilities: they supply
diffusivities, a charge mobility and a transference number, and the closures
here derive what the balances need.

The closures return expressions; nothing here knows about balances or models.
Effective properties enter through ``efficiency``, the factor (or the tensor
component) that a rule of :mod:`.effective` gives for the phase.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pybamm

from .thermodynamics import F, MixingFunction, R


@dataclass(frozen=True)
class OnsagerCoefficients:
    """Onsager coefficients of two mobile charged species (SEI 2, Eq. 9).

    ``D11`` and ``D22`` are the self-diffusivities of species 1 (the lithium ion)
    and 2 (the anion in the electrolyte, the electron in the SEI), and ``D12``
    the cross-coefficient, all in m2.s-1.
    """

    D11: Any
    D22: Any
    D12: Any

    @property
    def _sum(self):
        return self.D11 + self.D22 - 2 * self.D12

    def molar_conductivity(self, T):
        """Lambda [S.m2.mol-1], Eq. (9a)."""
        return F**2 / (R * T) * self._sum

    @property
    def transference_number(self):
        """t, Eq. (9a)."""
        return (self.D11 - self.D12) / self._sum

    @property
    def chemical_diffusivity(self):
        """D [m2.s-1], Eq. (9b)."""
        return 2 * (self.D11 * self.D22 - self.D12**2) / self._sum

    @property
    def coupling(self):
        """Diffusion-migration coupling S [A.m2.mol-1], Eq. (9b)."""
        return F * (self.D11 - self.D22)

    @property
    def is_dissipative(self) -> bool:
        """Whether the Onsager matrix is positive semi-definite, as the second
        law requires. For numbers only."""
        return bool(
            self.D11 >= 0 and self.D22 >= 0 and self.D11 * self.D22 - self.D12**2 >= 0
        )


class _TwoCarrierFluxes:
    """The current density and the molar flux of a two-carrier phase, from its
    conductivity, its gradient coefficient and its transference number."""

    def diffusion_coefficient(self, y, efficiency=1.0):
        """Coefficient of -grad y in the current density [A.m-1]. By Eq. (10)
        it is (R T / F) (2 t - 1) Gamma sigma / y."""
        thermal = R * self.T / F * (2 * self.t_plus - 1)
        return thermal * self.mixing.Gamma(y) * self.conductivity(y, efficiency) / y

    def diffusion_current(self, y, efficiency=1.0):
        """Part of the current density driven by the gradient of y [A.m-2]."""
        return -self.diffusion_coefficient(y, efficiency) * pybamm.grad(y)

    def current(self, y, phi, efficiency=1.0):
        """Current density i [A.m-2], Eq. (11a)."""
        ohmic = self.conductivity(y, efficiency) * pybamm.grad(phi)
        return self.diffusion_current(y, efficiency) - ohmic

    def drift(self, current):
        """Part t i / F of the molar flux carried by the current, Eq. (11b)
        [mol.m-2.s-1]."""
        return self.t_plus / F * current

    def diffusion_potential(self, y):
        """(R T / F) (2 t - 1) f(y) [V]. With a constant transference number
        the current density is a gradient,

            i = -sigma grad [phi + diffusion_potential(y)],

        so that the potential in brackets can be solved for in place of phi,
        with a charge balance that has no diffusion part. Its differences
        between two points are then those of f, whatever the profile of y
        between them, which a product of a coefficient and a gradient of y is
        not when y is steep."""
        return R * self.T / F * (2 * self.t_plus - 1) * self.mixing.f(y)

    def potential_drop(self, ohmic_drop, y_start, y_end):
        """Potential at the end of a path through the phase less that at its
        start [V], in closed form:

            delta phi = -int i / sigma ds - (R T / F) (2 t - 1) [f(y_end) - f(y_start)].

        It is Eq. (11a) solved for grad phi, with Gamma grad y / y = grad f,
        and integrated. The second term needs only the two ends.

        Where the current along the path is known, as across a layer that
        stores no charge, this replaces a charge balance: the potential is not
        an unknown.

        Parameters
        ----------
        ohmic_drop
            The integral of i / sigma along the path [V], with i the current
            density along it and sigma that of :meth:`conductivity`. It depends
            on the geometry, which the closure does not know.
        y_start, y_end
            Occupancies at the two ends of the path.
        """
        thermal = R * self.T / F * (2 * self.t_plus - 1)
        return -ohmic_drop - thermal * (self.mixing.f(y_end) - self.mixing.f(y_start))


def transference_number_without_coupling(D, molar_conductivity, T=298.15):
    """Transference number of the faster carrier in a two-carrier phase whose
    Onsager cross-coefficient vanishes.

    With D12 = 0, Eq. (9) ties the three transport parameters together,

        D = 2 t (1 - t) Lambda R T / F^2,

    so the diffusivity and the molar conductivity fix t up to which carrier is
    the faster: this returns the root t >= 1/2, and 1 - t is the other. In an
    SEI that conducts ions and nearly blocks electrons it is the share of the
    current that the ions carry.

    Parameters
    ----------
    D
        Diffusivity [m2.s-1].
    molar_conductivity
        Lambda [S.m2.mol-1].
    T
        Temperature [K].
    """
    x = 2 * D * F**2 / (molar_conductivity * R * T)
    if not isinstance(x, pybamm.Symbol) and np.any(np.asarray(x) > 1):
        msg = (
            "No transference number gives this diffusivity without a "
            "cross-coefficient: 2 D F^2 / (Lambda R T) must not exceed 1"
        )
        raise ValueError(msg)
    return (1 + np.sqrt(1 - x)) / 2


@dataclass(frozen=True)
class TwoCarrierTransport(_TwoCarrierFluxes):
    """Transport in a phase with two mobile charged species on a neutral
    background: the electrolyte and the SEI (SEI 2, Eqs. 9-11).

        i = -S c_tot Gamma grad y - sigma grad phi,     sigma = c_tot y Lambda,
        N = -D c_tot Gamma grad y + t i / F.

    The molar conductivity is Lambda = F lambda, and the coupling S is not a
    parameter: it follows from the constraint of Eq. (10),

        S = (R T / F) (2 t - 1) Lambda,

    which therefore holds for any parameter set.

    Parameters
    ----------
    mixing
        Mixing function of the phase.
    c_tot
        Total site concentration [mol.m-3].
    D
        Chemical diffusivity [m2.s-1].
    lambda_
        Charge mobility [m2.V-1.s-1] (``lambda_e`` in the electrolyte).
    t_plus
        Transference number of the lithium ion, constant.
    T
        Temperature [K].
    """

    mixing: MixingFunction
    c_tot: Any
    D: Any
    lambda_: Any
    t_plus: Any
    T: Any = 298.15

    @property
    def molar_conductivity(self):
        """Lambda = F lambda [S.m2.mol-1]."""
        return F * self.lambda_

    @property
    def coupling(self):
        """Diffusion-migration coupling S [A.m2.mol-1], from Eq. (10)."""
        return R * self.T / F * (2 * self.t_plus - 1) * self.molar_conductivity

    def conductivity(self, y, efficiency=1.0):
        """sigma = c_tot y Lambda [S.m-1]."""
        return efficiency * self.c_tot * y * self.molar_conductivity

    def gradient_coefficient(self, y, efficiency=1.0):
        """Coefficient K = D c_tot Gamma of -grad y in the molar flux
        [mol.m-1.s-1]."""
        return efficiency * self.D * self.c_tot * self.mixing.Gamma(y)

    def diffusion_coefficient(self, y, efficiency=1.0):
        """Coefficient S c_tot Gamma of -grad y in the current density
        [A.m-1]."""
        return efficiency * self.coupling * self.c_tot * self.mixing.Gamma(y)

    @property
    def onsager(self) -> OnsagerCoefficients:
        """The Onsager coefficients behind (D, lambda, t): Eq. (9) inverted."""
        total = R * self.T / F**2 * self.molar_conductivity
        D12 = self.D / 2 - self.t_plus * (1 - self.t_plus) * total
        return OnsagerCoefficients(
            D11=self.t_plus * total + D12,
            D22=(1 - self.t_plus) * total + D12,
            D12=D12,
        )

    @property
    def is_dissipative(self) -> bool:
        """Whether the parameters satisfy the second law. For numbers only.

        With Eq. (10) built in, this holds if and only if D >= 0 and
        lambda >= 0, whatever the transference number.
        """
        return self.onsager.is_dissipative


@dataclass(frozen=True)
class MeasuredTwoCarrierTransport(_TwoCarrierFluxes):
    """Two-carrier transport from measured property functions, as tabulated for
    battery electrolytes and used by PyBaMM's models.

    The fluxes are those of :class:`TwoCarrierTransport`, with the conductivity
    sigma(c) given directly and the molar flux written as

        N = -D(c) grad c + t i / F,

    so that the measured diffusivity D already contains the thermodynamic
    factor. The constraint of Eq. (10) is still built in: the part of the
    current driven by the gradient of y follows from sigma, t and Gamma.

    Parameters
    ----------
    mixing
        Mixing function of the phase.
    c_tot
        Total site concentration [mol.m-3].
    conductivity_function
        Conductivity [S.m-1] as a function of concentration [mol.m-3].
    diffusivity_function
        Measured diffusivity [m2.s-1], thermodynamic factor included, as a
        function of concentration [mol.m-3].
    t_plus
        Transference number of the lithium ion.
    T
        Temperature [K].
    """

    mixing: MixingFunction
    c_tot: Any
    conductivity_function: Callable
    diffusivity_function: Callable
    t_plus: Any
    T: Any = 298.15

    def conductivity(self, y, efficiency=1.0):
        """sigma(c) [S.m-1]."""
        return efficiency * self.conductivity_function(self.c_tot * y)

    def gradient_coefficient(self, y, efficiency=1.0):
        """Coefficient K = D(c) c_tot of -grad y in the molar flux
        [mol.m-1.s-1]."""
        return efficiency * self.diffusivity_function(self.c_tot * y) * self.c_tot


@dataclass(frozen=True)
class MeasuredDiffusion:
    """Diffusion of intercalated lithium with a measured chemical diffusivity,

        N = -c_max D(y) grad y,

    in which D already contains the thermodynamic factor.

    Parameters
    ----------
    c_max
        Maximum concentration [mol.m-3].
    diffusivity_function
        Chemical diffusivity [m2.s-1] as a function of stoichiometry.
    """

    c_max: Any
    diffusivity_function: Callable

    def diffusivity(self, y):
        """Chemical diffusivity D(y) [m2.s-1]."""
        return self.diffusivity_function(y)

    def gradient_coefficient(self, y):
        """Coefficient K = c_max D(y) of -grad y in the molar flux
        [mol.m-1.s-1]."""
        return self.c_max * self.diffusivity(y)


@dataclass(frozen=True)
class LatticeDiffusion:
    """Diffusion of intercalated lithium in the active material (SEI 2, Eq. 8a),

        N = -c_max D0 y (1 - y) Gamma grad y.

    The factor y (1 - y) is the mobility of a lattice gas: both an empty and a
    full lattice hinder the motion of lithium.

    Parameters
    ----------
    mixing
        Mixing function of the active material.
    c_max
        Maximum concentration [mol.m-3].
    D0
        Reference diffusivity [m2.s-1].
    """

    mixing: MixingFunction
    c_max: Any
    D0: Any

    def diffusivity(self, y):
        """Chemical diffusivity D0 y (1 - y) Gamma [m2.s-1]."""
        return self.D0 * y * (1 - y) * self.mixing.Gamma(y)

    def gradient_coefficient(self, y):
        """Coefficient K = c_max D0 y (1 - y) Gamma of -grad y in the molar flux
        [mol.m-1.s-1]."""
        return self.c_max * self.diffusivity(y)


@dataclass(frozen=True)
class LatticeMobility:
    """Diffusion of intercalated lithium driven by the gradient of its chemical
    potential mu, in units of R T,

        N = -c_max D0 y (1 - y) grad mu.

    This is the form for a material that changes phase, whose chemical
    potential is that of :class:`~.thermodynamics.GradientEnergy` and is not a
    function of y alone. Where it is, mu = f(y), the flux is
    -c_max D0 (1 - y) Gamma grad y: Fickian diffusion, backwards where
    Gamma < 0.

    The mobility is not that of :class:`LatticeDiffusion`, whose flux in the
    same terms is -c_max D0 y^2 (1 - y) grad mu: the two differ by a factor y.

    Parameters
    ----------
    c_max
        Maximum concentration [mol.m-3].
    D0
        Reference diffusivity [m2.s-1]: the diffusivity of a dilute, ideal
        lattice.
    """

    c_max: Any
    D0: Any

    def mobility(self, y):
        """Coefficient M = c_max D0 y (1 - y) of -grad mu in the molar flux
        [mol.m-1.s-1]."""
        return self.c_max * self.D0 * y * (1 - y)

    def gradient_coefficient(self, y, mixing: MixingFunction):
        """Coefficient K = M Gamma / y = c_max D0 (1 - y) Gamma of -grad y in
        the molar flux [mol.m-1.s-1], when the chemical potential is the
        mixing function alone."""
        return self.c_max * self.D0 * (1 - y) * mixing.Gamma(y)


def ohmic_current(conductivity, phi, efficiency=1.0):
    """Current density i = -sigma grad phi of an electronic conductor [A.m-2]
    (SEI 2, Eq. 8b)."""
    return -efficiency * conductivity * pybamm.grad(phi)
