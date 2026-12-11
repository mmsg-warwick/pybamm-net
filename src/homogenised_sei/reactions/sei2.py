"""The reactions of SEI 2 and of the full system for spherical particles."""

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
