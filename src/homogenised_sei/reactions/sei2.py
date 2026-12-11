"""The reactions of SEI 2 and of the full system for spherical particles."""

from collections.abc import Mapping
from typing import Any

from ..constitutive.thermodynamics import F, R
from ..species.sei2 import (
    ACTIVE_MATERIAL,
    ELECTROLYTE,
    ELECTRON,
    INTERCALATED_LITHIUM,
    LITHIUM_ION,
    SEI,
    SEI_PRODUCT,
    SOLVENT,
)
from .reaction import Reaction

#: Intercalation without an SEI: Li+|e + e-|s <=> Li|s. It is the sum of the
#: reactions "int" and "ion" of Eq. (15), with the SEI between them removed, so
#: that delta phi = phi_s - phi_e and Theta = f_e(y_e) - f_s(y_s) (Table 2).
INTERCALATION = Reaction.from_sides(
    "intercalation",
    left=[(LITHIUM_ION, ELECTROLYTE), (ELECTRON, ACTIVE_MATERIAL)],
    right=[(INTERCALATED_LITHIUM, ACTIVE_MATERIAL)],
    current=(ACTIVE_MATERIAL, ELECTROLYTE),
)

#: Intercalation at the inner face of the SEI: Li+|SEI + e-|s <=> Li|s, with
#: delta phi = phi_s - phi_SEI and Theta = f_SEI(y_SEI) - f_s(y_s).
SEI_INTERCALATION = Reaction.from_sides(
    "SEI intercalation",
    left=[(LITHIUM_ION, SEI), (ELECTRON, ACTIVE_MATERIAL)],
    right=[(INTERCALATED_LITHIUM, ACTIVE_MATERIAL)],
    current=(ACTIVE_MATERIAL, SEI),
)

#: Electron transfer at the inner face of the SEI: e-|SEI <=> e-|s, with
#: delta phi = phi_s - phi_SEI = (R T / F) (delta_g - f_SEI). The electrons of
#: the active material have no mixing term. It is fast: the potential of the
#: layer at its inner face follows from it, and its current is a result.
ELECTRON_TRANSFER = Reaction.from_sides(
    "electron transfer",
    left=[(ELECTRON, SEI)],
    right=[(ELECTRON, ACTIVE_MATERIAL)],
    current=(ACTIVE_MATERIAL, SEI),
)

#: Ion transfer at the outer face of the SEI: Li+|e <=> Li+|SEI, with
#: delta phi = phi_SEI - phi_e and Theta = f_e(y_e) - f_SEI(y_SEI).
ION_TRANSFER = Reaction.from_sides(
    "ion transfer",
    left=[(LITHIUM_ION, ELECTROLYTE)],
    right=[(LITHIUM_ION, SEI)],
    current=(SEI, ELECTROLYTE),
)

#: Formation at the outer face of the SEI: Li+|e + solvent + e-|SEI -> product,
#: with delta phi = phi_SEI - phi_e and
#: Theta = f_e(y_e) + ln(1 - 2 y_e) + f_SEI(y_SEI), the middle term being the
#: activity of the free solvent. It runs one way: the layer does not dissolve.
FORMATION = Reaction.from_sides(
    "formation",
    left=[(LITHIUM_ION, ELECTROLYTE), (SOLVENT, ELECTROLYTE), (ELECTRON, SEI)],
    right=[(SEI_PRODUCT, SEI)],
    current=(SEI, ELECTROLYTE),
)


def reference_gibbs_energies(
    delta_g_intercalation, f_ref: Mapping[str, Any], formation_affinity, T
) -> dict[str, Any]:
    """Gibbs energies of the reactions of a particle with an SEI, in units of
    R T, from a reference state.

    Only their sum over a path is measured: intercalation through the layer is
    SEI intercalation after ion transfer, so the two add up to
    ``delta_g_intercalation``, that of the cell without the layer. The rest is
    fixed by a state at which

    * ion transfer is at equilibrium with the layer at the potential of the
      electrolyte;
    * intercalation at the inner face is at equilibrium;
    * formation is ``formation_affinity`` [V] above ion transfer.

    ``f_ref`` holds the logarithms of the activities at that state under the
    names of the three phases, as :meth:`Reaction.mixing_term` takes them.
    Returns the energies under the names of the reactions.
    """
    ion = ION_TRANSFER.mixing_term(f_ref)
    inner = delta_g_intercalation - ion
    electron = (
        ELECTRON_TRANSFER.mixing_term(f_ref)
        + SEI_INTERCALATION.mixing_term(f_ref)
        - inner
    )
    formation = FORMATION.mixing_term(f_ref) - F * formation_affinity / (R * T)
    return {
        ION_TRANSFER.name: ion,
        SEI_INTERCALATION.name: inner,
        ELECTRON_TRANSFER.name: electron,
        FORMATION.name: formation,
    }
